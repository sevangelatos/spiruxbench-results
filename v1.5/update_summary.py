#!/usr/bin/env python3
"""Update this summary directory from the benchmark results in runs/.

The summary directory holds one re-rendered copy of each run's report.html
plus an index.html that ranks every listed run. When scores.json is available,
the page, index, and trajectories use the same live score snapshot and run
artifacts. Otherwise they use the saved report.json. Links are rebased to
../runs/<run>/ so they resolve from this directory.

A run needs a re-render when the report data or redact choice changes, or
when the stored page is missing. Nothing
is written until the user confirms each individual change, so a partially
written run can be skipped and picked up on a later pass. At each prompt you
can answer y, n, or type the artifact filename to use. A declined new run
stays unmapped and is offered again on the next pass, while a declined
update keeps the run listed in the index.

Every non-dry pass also rewrites trajectories.html, three linked graphs
(passed solutions, accumulated score, cumulative context tokens) over the runs
listed in the index. The page loads the vendored plotly.js bundle
(trajectories.PLOTLY_BUNDLE) from this directory and needs no network.

By default the stored page drops the embedded prompt, the agent logs,
and the links to the prompt, session log, workspace, and log files, so it
can be shared without the run's task materials. Pass --no-redact to keep
those parts (for example when the run is already public or is not shared).

An optional runs/<run>/title.json customizes the displayed name: a JSON
object with a required "title", an optional "subtitle", and an optional
"logo" naming a file in this directory's assets/ folder. It is shown in the
index row and in the stored report page, and its contents are part of the
change-detection digest. For a run without a title.json, the summary uses
an in-memory placeholder (title = run directory name, subtitle = model name,
logo = best lab match or generic.svg) without modifying the run directory.

Usage:
    python3 summary/update_summary.py             # interactive (redacted by default)
    python3 summary/update_summary.py --dry-run   # report only, write nothing
    python3 summary/update_summary.py --yes       # accept all changes
    python3 summary/update_summary.py --no-redact # keep prompts, logs, and task links

Options --runs-dir and --summary-dir override the default locations, which
are resolved relative to this script: runs/ in the repository root and the
directory containing this file. Use --challenges for a custom challenge root.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# harness/ holds report.py; the repo root is needed for its harness.* fallback imports.
for _p in (os.path.join(ROOT, "harness"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import challenges_page  # noqa: E402  harness/challenges_page.py, per-challenge breakdown
import report  # noqa: E402  harness/report.py, shared with the runs/ reports
import trajectories  # noqa: E402  harness/trajectories.py, the trajectory graphs page

MAP_FILE = "run_map.json"
INDEX_FILE = "index.html"
TRAJECTORIES_FILE = "trajectories.html"
CHALLENGES_FILE = "challenges.html"

NAME_PATTERN = r"[A-Za-z0-9._ -]+"


def report_path(run_dir: str) -> str:
    return os.path.join(run_dir, "report.html")


def totals_path(run_dir: str) -> str:
    return os.path.join(run_dir, "report.json")


def load_report(run_dir: str, challenges_dir: Path, *,
                use_current_weights: bool = True) -> tuple[dict, bytes]:
    """Return one report snapshot and its stable digest input."""
    run_path = Path(run_dir)
    try:
        scores = report.load_scores(run_path / "scores.json")
    except FileNotFoundError:
        scores = None

    cache = run_path / "report.json"
    try:
        raw = cache.read_bytes()
        saved = json.loads(raw)
        if not isinstance(saved, dict):
            raise ValueError(f"{cache} must contain an object")
    except (OSError, ValueError):
        if scores is None:
            raise
        saved = {}
    if scores is None:
        return saved, raw

    # Keep metadata for archived/custom tasks whose manifests aren't available.
    metadata = {c["id"]: c for c in saved.get("challenges") or []
                if isinstance(c, dict) and isinstance(c.get("id"), str)}
    requested = (saved.get("model") or {}).get("requested")
    data = report.build_report(run_path, challenges_dir, requested, scores=scores,
                               manifest_fallback=metadata,
                               use_current_weights=use_current_weights)
    stable = {key: value for key, value in data.items() if key != "generated_at"}
    return data, json.dumps(stable, sort_keys=True).encode()


def propose_filename(model: str, run_id: str) -> str:
    """Derive a readable artifact name from the reported model name."""
    base = (model or run_id).rsplit("/", 1)[-1]
    parts = [p for p in base.split(":") if p]
    if parts:
        parts[0] = re.sub(r"-gguf$", "", parts[0], flags=re.I)
    name = "_".join(parts) or run_id
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name if name.lower().endswith(".html") else name + ".html"


def existing_artifacts(summary_dir: str) -> set:
    """Return the .html files already in the summary directory, excluding generated pages.

    These names are claimed too, so a hand-placed file the script does not own
    is never overwritten.
    """
    if not os.path.isdir(summary_dir):
        return set()
    generated = {INDEX_FILE, TRAJECTORIES_FILE, CHALLENGES_FILE}
    return {f for f in os.listdir(summary_dir)
            if f.endswith(".html") and f not in generated}


def unique_name(name: str, taken: set) -> str:
    """Return `name`, or a -2/-3/... variant of it, that is not in `taken`."""
    stem = re.sub(r"\.html$", "", name)
    candidate, n = name, 2
    while candidate in taken:
        candidate = f"{stem}-{n}.html"
        n += 1
    return candidate


def load_map(summary_dir: str) -> dict:
    """Return the run id -> {file, digest, redacted} map, empty if absent.

    The digest identifies the data used to render the stored page; None means
    the page needs re-rendering.
    """
    path = os.path.join(summary_dir, MAP_FILE)
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            mapping = {}
            for key, value in data.items():
                if isinstance(value, str):
                    mapping[key] = {"file": value, "digest": None, "redacted": False}
                elif (isinstance(value, dict) and isinstance(value.get("file"), str)
                      and isinstance(value.get("redacted"), bool)):
                    mapping[key] = {"file": value["file"],
                                    "digest": value.get("digest"),
                                    "redacted": value["redacted"]}
            return mapping
    return {}


def save_map(summary_dir: str, mapping: dict) -> None:
    """Persist the run id -> {file, digest, redacted} map."""
    path = os.path.join(summary_dir, MAP_FILE)
    ordered = {k: {"file": v["file"], "digest": v["digest"], "redacted": v["redacted"]}
               for k, v in sorted(mapping.items())}
    with open(path, "w") as fh:
        json.dump(ordered, fh, indent=2)
        fh.write("\n")


def discover_runs(runs_dir: str) -> list:
    """Return runs with live scores or a cached report JSON."""
    runs = []
    for entry in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, entry)
        if not os.path.isdir(d) or entry.startswith("."):
            continue
        # report.html is only a generated view; summary renders its own copy.
        # Live scores can rebuild the report, while report.json is the fallback.
        if os.path.exists(os.path.join(d, "scores.json")) or os.path.exists(totals_path(d)):
            runs.append((entry, d))
    return runs


def read_totals(report_data: dict, run_id: str) -> dict:
    """Return the index row data for a run, zeroing any null totals.

    run_id comes from the runs/ directory name, which is also the map key,
    the index row's link text, and the base of the stored page's file links,
    so rows stay addressable even if report.json disagrees about its own id.
    """
    totals = report_data.get("totals", {})
    # report.py writes null for final_score_pct when the weight total is zero.
    title = report_data.get("title") or {}
    return {
        "run_id": run_id,
        "title": title.get("title") or "",
        "subtitle": title.get("subtitle") or "",
        "logo": title.get("logo") or "",
        "model": (report_data.get("model") or {}).get("name") or "unknown",
        "challenges": int(totals.get("challenges") or 0),
        "passed": int(totals.get("passed") or 0),
        "failed": int(totals.get("failed") or 0),
        "error": int(totals.get("error") or 0),
        "score": float(totals.get("sum_final_score") or 0.0),
        "max_possible": float(totals.get("max_possible") or 0.0),
        "pct": float(totals.get("final_score_pct") or 0.0) * 100.0,
        # None when no task in the run has session logs.
        "avg_tokens": totals.get("avg_context_tokens_per_task"),
        "context_tasks": sum("usage" in c for c in report_data.get("challenges", [])),
        "avg_time": report.avg_duration_s(report_data),
        "duration_tasks": sum(report.efficiency.number(c.get("duration_s")) and c["duration_s"] >= 0
                              for c in report_data.get("challenges", [])),
        "efficiency": report_data.get("efficiency") or {},
    }


def seed_mapping(runs: list, reports: dict, mapping: dict, summary_dir: str) -> None:
    """Claim an existing summary copy by its expected name for unmapped runs.

    This recovers the run -> artifact mapping for artifacts created before the
    map file existed. Claimed copies are marked with a null digest, so the
    first pass re-renders them under the same name.
    """
    claimed = {v["file"] for v in mapping.values()}
    for run_id, run_dir in runs:
        if run_id in mapping:
            continue
        model = (reports[run_id].get("model") or {}).get("name") or "unknown"
        name = propose_filename(model, run_id)
        if name not in claimed and os.path.isfile(os.path.join(summary_dir, name)):
            mapping[run_id] = {"file": name, "digest": None, "redacted": False}
            claimed.add(name)
            print(f"claimed existing artifact {name} for run {run_id}")


def ask_name(prompt: str, default: str | None = None) -> str | None:
    """Ask the user for an artifact filename.

    Returns the filename to use, or None when the user declines. An empty answer
    or y selects `default`, which is only offered when a default is given.
    """
    suffix = " [Y/n or filename]: " if default else " [filename or n]: "
    help_text = "  answer y or n, or type a filename ending in .html" if default \
        else "  type a filename ending in .html, or n to skip"
    while True:
        try:
            answer = input(prompt + suffix).strip()
        except EOFError:
            print()
            return None
        low = answer.lower()
        if low in ("n", "no"):
            return None
        if default and low in ("", "y", "yes"):
            return default
        if re.fullmatch(NAME_PATTERN, answer):
            return answer if answer.lower().endswith(".html") else answer + ".html"
        print(help_text)


def confirm_run(run_id: str, state: str, name: str, mode: str) -> str | None:
    """Ask whether to store this run's re-rendered report; return its filename or None."""
    print(f"\n{run_id}: {state}")
    print(f"  artifact -> {name}")
    if mode == "yes":
        return name
    if mode == "skip":
        return None
    return ask_name(f"  store {state} report for {run_id}?", default=name)


def title_for_summary(run_dir: str, run_id: str, model: str) -> tuple[dict | None, bytes]:
    """Return the title override and digest bytes without modifying the run."""
    path = os.path.join(run_dir, "title.json")
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            raw = fh.read()
        return report.load_title_file(Path(run_dir)), raw
    title = report.placeholder_title(run_id, model)
    return title, (json.dumps(title, indent=2) + "\n").encode()


def render_index(rows: list) -> str:
    """Render index.html, ranked by final score.

    Row links point at the stored artifacts in this directory, so the directory
    is self-contained and a redacted page is never bypassed. A run stays listed
    even when its copy is out of date or missing.
    """
    rows = sorted(rows, key=lambda r: -r["score"])
    body = []
    for i, r in enumerate(rows, 1):
        href = html.escape(r["artifact"])
        run_label = r["title"] or r["run_id"]
        sub_label = r["subtitle"] or r["model"]
        # Sorted by the visible label; escaped so quotes still parse after readback.
        # data-s columns must line up with the table headers in order.
        # Sort keys use -1 when the raw value is absent so undefined ratios sort first.
        score = r["score"]
        avg_tokens = r["avg_tokens"]
        avg_time = r["avg_time"]
        avg = avg_tokens if avg_tokens is not None else -1
        avg_time_key = avg_time if avg_time is not None else -1
        ratios = r.get("efficiency", {})
        score_per_sec = ratios.get("points_per_second")
        score_per_1k = ratios.get("points_per_1k_output")
        estimate = ratios.get("legacy_points_per_1k_output")
        if score_per_1k is None and estimate is not None:
            score_per_1k = estimate
        logo = r["logo"] or report.get_logo(run_label or sub_label) \
            or report.GENERIC_LOGO
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", logo):
            logo = report.GENERIC_LOGO
        # data-s order must match the <th> order: pct stays last (% of max).
        # Index 11 holds the chart-bar icon and is not a sortable column.
        # Index 12 holds the run's results filename (used by the chart's
        # clickable bar links) and is also not a sortable column.
        data = html.escape(json.dumps([i, run_label, r["passed"], r["failed"],
                                      r["error"], round(score, 2), avg, avg_time_key,
                                      score_per_sec if score_per_sec is not None else -1,
                                      score_per_1k if score_per_1k is not None else -1, round(r["pct"], 2),
                                      logo, r["artifact"]]))
        basis = ratios.get("basis") or "standard"
        error_tasks = ratios.get("error_tasks") or []
        errors_tag = ""
        if error_tasks:
            errors_tag = (f' <small title="Infrastructure failures: '
                          f'{html.escape(", ".join(error_tasks), quote=True)}">errors</small>')
        bar = round(r["pct"], 1)
        avg_time_str = f"{report.compact(avg_time)}s" if avg_time is not None else '—'
        def ratio_cell(value, reason):
            if value is not None:
                label = f'{ratios.get("tasks", "?")} tasks; suite {ratios.get("suite", "")[:12]}'
                tag = ""
                if ratios.get("basis") == "legacy":
                    label += "; legacy run, fixed historical weights, settings may differ"
                    tag = " <small>legacy</small>"
                if ratios.get("basis") == "mixed":
                    label += f'; mixed protocol: {ratios["comparison_note"]}'
                    tag = " <small>mixed</small>"
                return f'<td class="n" title="{html.escape(label, quote=True)}">{value:.3f}{tag}</td>\n'
            tooltip = html.escape(ratios.get(reason, "No verified comparison evidence"), quote=True)
            return f'<td class="n muted" title="{tooltip}">—</td>\n'
        logo_img = f'<img class="run-logo" src="assets/{html.escape(logo, quote=True)}" width="32" height="32" alt="">'
        rank_cls = f" rank-{i}" if i <= 3 else ""
        pass_rate = f'{r["passed"]}/{r["challenges"]}' if r["challenges"] else "0/0"
        search_blob = html.escape(f"{run_label} {sub_label} {r['run_id']} {basis}".lower(), quote=True)
        body.append(
            f'<tr data-s="{data}" data-basis="{html.escape(basis, quote=True)}" '
            f'data-errors="{"1" if error_tasks else "0"}" data-challenges="{r["challenges"]}" '
            f'data-max="{r["max_possible"]:.2f}" data-sub="{html.escape(sub_label, quote=True)}" '
            f'data-search="{search_blob}">'
            f'<td class="rank-cell"><span class="rank-badge{rank_cls}">{i}</span></td>\n'
            f'<td class="run-col"><div class="run-cell">{logo_img}'
            f'<div class="run-meta"><a href="{href}">{html.escape(run_label)}</a>{errors_tag}'
            f'<div class="m" title="{html.escape(sub_label, quote=True)}">{html.escape(sub_label)}</div></div></div></td>\n'
            f'<td class="n"><span class="pill pill-pass">{r["passed"]}</span></td>'
            f'<td class="n"><span class="pill pill-fail">{r["failed"]}</span></td>'
            f'<td class="n"><span class="pill pill-err{"" if r["error"] else " is-zero"}">{r["error"]}</span></td>\n'
            f'<td class="n score-cell"><strong>{score:.2f}</strong> <span class="d">/ {r["max_possible"]:.2f}</span></td>\n'
            f'<td class="n" title="{r.get("context_tasks", 0)} tasks with context data">{report.compact(avg_tokens)}</td>\n'
            f'<td class="n" title="{r.get("duration_tasks", 0)} tasks with timing data">{avg_time_str}</td>\n'
            + ratio_cell(score_per_sec, "wall_unavailable")
            + ratio_cell(score_per_1k, "output_unavailable")
            + f'<td class="bar" title="{pass_rate} challenges passed"><div class="bar-track"><i style="width:{bar}%"></i></div><b>{bar:.1f}%</b></td></tr>'
        )
    spans = {r["challenges"] for r in rows}
    maxima = {r["max_possible"] for r in rows}
    if len(spans) == 1 and len(maxima) == 1:
        scale = f"summed over {rows[0]['challenges']} challenges (max {rows[0]['max_possible']:.2f})"
    elif not spans:
        scale = "summed over 0 challenges (max 0.00)"
    else:
        scale = (f"summed over {min(spans)}-{max(spans)} challenges, with maxima "
                 f"from {min(maxima):.2f} to {max(maxima):.2f}, varying by run")
    total_runs = len(rows)
    top_run = rows[0] if rows else None
    top_name = html.escape((top_run["title"] or top_run["run_id"]) if top_run else "—")
    top_score = f'{top_run["score"]:.2f}' if top_run else "0.00"
    top_pct = f'{top_run["pct"]:.1f}%' if top_run else "0.0%"
    top_href = html.escape(top_run["artifact"]) if top_run else "#"
    fastest_rows = [r for r in rows if (r.get("efficiency") or {}).get("points_per_second") is not None]
    fastest_run = max(fastest_rows, key=lambda r: r["efficiency"]["points_per_second"]) if fastest_rows else None
    fastest_val = f'{fastest_run["efficiency"]["points_per_second"]:.3f}' if fastest_run else "—"
    fastest_name = html.escape((fastest_run["title"] or fastest_run["run_id"]) if fastest_run else "No timed runs")
    eff_rows = []
    for r in rows:
        ef = r.get("efficiency") or {}
        v = ef.get("points_per_1k_output")
        if v is None:
            v = ef.get("legacy_points_per_1k_output")
        if v is not None:
            eff_rows.append((v, r))
    tok_run = max(eff_rows, key=lambda x: x[0]) if eff_rows else None
    tok_val = f'{tok_run[0]:.3f}' if tok_run else "—"
    tok_name = html.escape((tok_run[1]["title"] or tok_run[1]["run_id"]) if tok_run else "No token data")
    max_challenges = max(spans) if spans else 0
    return f"""<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AD-100 run scores</title>
<style>
:root{{
  color-scheme:dark;
  --bg:#090d13;
  --bg-elev:#0f1520;
  --surface:#131b27;
  --surface-2:#1a2434;
  --surface-hover:#1f2c40;
  --border:#233044;
  --border-subtle:#1b2535;
  --text:#edf2f7;
  --text-muted:#8fa1b8;
  --text-faint:#657790;
  --accent:#4ea1ff;
  --accent-soft:rgba(78,161,255,.14);
  --accent-border:rgba(78,161,255,.35);
  --green:#34d399;
  --green-soft:rgba(52,211,153,.14);
  --amber:#fbbf24;
  --amber-soft:rgba(251,191,36,.15);
  --red:#f87171;
  --red-soft:rgba(248,113,113,.14);
  --purple:#a78bfa;
  --radius:14px;
  --radius-sm:9px;
  --rank-w:2.75rem;
  --shadow:0 8px 30px rgba(0,0,0,.35);
  --font-sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Inter,Helvetica,Arial,sans-serif;
  --font-mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
}}
:root[data-theme="light"]{{
  color-scheme:light;
  --bg:#f4f7fb;
  --bg-elev:#ffffff;
  --surface:#ffffff;
  --surface-2:#eef3f9;
  --surface-hover:#e8eff8;
  --border:#d6e0ec;
  --border-subtle:#e6edf5;
  --text:#0f172a;
  --text-muted:#475569;
  --text-faint:#64748b;
  --accent:#2563eb;
  --accent-soft:rgba(37,99,235,.10);
  --accent-border:rgba(37,99,235,.28);
  --green:#059669;
  --green-soft:rgba(5,150,105,.12);
  --amber:#b45309;
  --amber-soft:rgba(217,119,6,.14);
  --red:#dc2626;
  --red-soft:rgba(220,38,38,.11);
  --purple:#7c3aed;
  --shadow:0 6px 24px rgba(15,23,42,.08);
}}
*{{box-sizing:border-box}}
html,body{{margin:0;padding:0}}
body{{
  background:radial-gradient(1200px 500px at 15% -10%,var(--accent-soft),transparent 60%),var(--bg);
  color:var(--text);
  font:14px/1.5 var(--font-sans);
  -webkit-font-smoothing:antialiased;
}}
a{{color:var(--accent);text-decoration:none}}
a:hover{{text-decoration:underline}}
.page{{max-width:1600px;margin:0 auto;padding:1.75rem 1.5rem 3rem}}

/* Top bar */
.topbar{{
  display:flex;align-items:flex-start;justify-content:space-between;gap:1rem;
  flex-wrap:wrap;margin-bottom:1.25rem;
}}
.brand h1{{
  font-size:1.55rem;line-height:1.2;letter-spacing:-.02em;margin:0 0 .35rem;
  display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;
}}
.badge-suite{{
  font-size:.72rem;font-weight:600;letter-spacing:.03em;text-transform:uppercase;
  color:var(--accent);background:var(--accent-soft);border:1px solid var(--accent-border);
  padding:.18rem .55rem;border-radius:999px;
}}
.subtitle{{color:var(--text-muted);margin:0;font-size:.9rem;max-width:72ch}}
.top-actions{{display:flex;align-items:center;gap:.55rem;flex-wrap:wrap}}
.btn{{
  display:inline-flex;align-items:center;gap:.45rem;
  padding:.5rem .9rem;border-radius:999px;font:600 .84rem/1 var(--font-sans);
  border:1px solid var(--border);background:var(--surface);color:var(--text);
  cursor:pointer;transition:background .15s,border-color .15s,transform .1s;
  text-decoration:none;white-space:nowrap;
}}
.btn:hover{{background:var(--surface-hover);border-color:var(--accent-border);text-decoration:none}}
.btn:active{{transform:translateY(1px)}}
.btn-primary{{
  background:var(--accent-soft);border-color:var(--accent-border);color:var(--accent);
}}
.btn-primary:hover{{background:rgba(78,161,255,.22)}}
.btn-icon{{padding:.5rem .7rem}}

/* KPI strip */
.kpis{{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.85rem;
  margin-bottom:1.15rem;
}}
.kpi{{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:.95rem 1.05rem;box-shadow:var(--shadow);min-width:0;
}}
.kpi-label{{font-size:.73rem;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--text-muted);margin-bottom:.35rem}}
.kpi-val{{font-size:1.35rem;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.15}}
.kpi-sub{{font-size:.79rem;color:var(--text-muted);margin-top:.28rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.kpi-val.accent{{color:var(--green)}}

/* Cards / panels */
.panel{{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  box-shadow:var(--shadow);margin-bottom:1.15rem;overflow:hidden;
}}
.panel-head{{
  display:flex;align-items:center;justify-content:space-between;gap:.75rem;flex-wrap:wrap;
  padding:.85rem 1.05rem;border-bottom:1px solid var(--border-subtle);background:var(--bg-elev);
}}
.panel-title{{font-size:.92rem;font-weight:700;display:flex;align-items:center;gap:.5rem}}
.panel-hint{{font-size:.78rem;color:var(--text-muted)}}

/* Segmented controls */
.seg{{
  display:inline-flex;background:var(--surface-2);border:1px solid var(--border);
  border-radius:999px;padding:3px;gap:2px;flex-wrap:wrap;
}}
.seg button{{
  border:0;background:transparent;color:var(--text-muted);font:600 .78rem/1 var(--font-sans);
  padding:.38rem .72rem;border-radius:999px;cursor:pointer;transition:background .15s,color .15s;
  white-space:nowrap;
}}
.seg button:hover{{color:var(--text)}}
.seg button.active{{background:var(--accent);color:#fff}}

/* Chart */
.chart-wrap{{overflow-x:auto;padding:.4rem .6rem .5rem}}
#chart{{position:relative;height:430px}}
.bar-icon{{position:absolute;pointer-events:none;z-index:4}}
.bar-link{{position:absolute;cursor:pointer;z-index:3;border-radius:6px;transition:background .12s}}
.bar-link:hover{{background:rgba(52,211,153,.10)}}

/* Toolbar */
.toolbar{{
  display:flex;align-items:center;justify-content:space-between;gap:.75rem;flex-wrap:wrap;
  padding:.85rem 1.05rem;border-bottom:1px solid var(--border-subtle);background:var(--bg-elev);
}}
.search-box{{
  position:relative;flex:1 1 240px;max-width:360px;
}}
.search-box svg{{
  position:absolute;left:.75rem;top:50%;transform:translateY(-50%);
  color:var(--text-faint);pointer-events:none;
}}
.search-box input{{
  width:100%;padding:.5rem .8rem .5rem 2.2rem;border-radius:999px;
  border:1px solid var(--border);background:var(--surface-2);color:var(--text);
  font:inherit;outline:none;transition:border-color .15s,box-shadow .15s;
}}
.search-box input:focus{{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}}
.toolbar-right{{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}}
.result-count{{font-size:.8rem;color:var(--text-muted);font-variant-numeric:tabular-nums}}
.chip-row{{display:flex;align-items:center;gap:.35rem;flex-wrap:wrap}}
.chip{{
  border:1px solid var(--border);background:var(--surface-2);color:var(--text-muted);
  border-radius:999px;padding:.34rem .7rem;font:600 .76rem/1 var(--font-sans);
  cursor:pointer;transition:all .15s;
}}
.chip:hover{{color:var(--text);border-color:var(--accent-border)}}
.chip.active{{background:var(--accent-soft);color:var(--accent);border-color:var(--accent-border)}}

/* Table */
.table-wrap{{overflow-x:auto}}
/* Right-edge fade: shown only while columns sit off-screen (see updateScrollHint). */
.table-fade{{position:relative}}
.table-fade::after{{
  content:"";position:absolute;top:0;right:0;bottom:0;width:1.5rem;z-index:6;
  pointer-events:none;background:linear-gradient(90deg,transparent,var(--surface));
  opacity:0;transition:opacity .2s;
}}
.table-fade.has-more::after{{opacity:1}}
body.view-cards .table-fade{{display:none}}
table{{border-collapse:separate;border-spacing:0;width:100%}}
#t{{min-width:960px}}
#t th,#t td{{box-sizing:border-box;padding:.6rem .55rem;border-bottom:1px solid var(--border-subtle);text-align:left;vertical-align:middle}}
#t thead th{{
  position:sticky;top:0;background:var(--bg-elev);color:var(--text-muted);
  font-size:.71rem;font-weight:700;text-transform:uppercase;letter-spacing:.03em;line-height:1.25;
  cursor:pointer;user-select:none;white-space:normal;border-bottom:1px solid var(--border);
  transition:color .15s;
}}
#t thead th.n{{max-width:7.4rem}}
#t thead th:hover{{color:var(--text)}}
#t thead th.sort-active{{color:var(--accent)}}
#t thead th .sort-ind{{display:inline-block;margin-left:.25rem;opacity:.85;font-size:.7rem}}
#t tbody tr{{transition:background .12s}}
#t tbody tr:hover td{{background:var(--surface-hover)}}
#t tbody tr.is-hidden{{display:none}}
.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
th.n{{text-align:right;white-space:normal}}
.th-short{{display:none}}
.muted{{color:var(--text-faint)}}
.d{{color:var(--text-muted);font-size:.82em}}
.score-cell strong{{font-weight:700;color:var(--text)}}

/* Sticky first two columns */
#t th:nth-child(1),#t td:nth-child(1){{
  position:sticky;left:0;width:var(--rank-w);min-width:var(--rank-w);background:var(--surface);z-index:2;
  padding:.6rem .4rem;text-align:center;
}}
#t th.run-col,#t td.run-col{{position:sticky;left:var(--rank-w);background:var(--surface);z-index:2}}
#t thead th:nth-child(1),#t thead th.run-col{{background:var(--bg-elev);z-index:4}}
#t td.run-col,#t th.run-col{{box-shadow:1px 0 0 var(--border)}}
#t tbody tr:hover td:nth-child(1),#t tbody tr:hover td.run-col{{background:var(--surface-hover)}}

.rank-badge{{
  display:inline-flex;align-items:center;justify-content:center;
  min-width:1.6rem;height:1.6rem;padding:0 .35rem;border-radius:999px;
  font-size:.76rem;font-weight:700;color:var(--text-muted);background:var(--surface-2);
}}
.rank-badge.rank-1{{background:rgba(251,191,36,.2);color:#fbbf24}}
.rank-badge.rank-2{{background:rgba(148,163,184,.22);color:#cbd5e1}}
.rank-badge.rank-3{{background:rgba(217,119,6,.22);color:#f59e0b}}
:root[data-theme="light"] .rank-badge.rank-1{{color:#b45309}}
:root[data-theme="light"] .rank-badge.rank-2{{color:#475569}}
:root[data-theme="light"] .rank-badge.rank-3{{color:#9a3412}}

.run-cell{{display:flex;align-items:center;gap:.6rem;min-width:12rem;max-width:18.5rem}}
.run-logo{{flex-shrink:0;border-radius:7px;background:var(--surface-2);padding:3px}}
.run-meta{{min-width:0;display:flex;flex-direction:column;gap:.08rem}}
.run-meta a{{font-weight:600;color:var(--text);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.run-meta a:hover{{color:var(--accent)}}
.m{{color:var(--text-muted);font-size:.76rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}

.pill{{
  display:inline-block;min-width:2rem;text-align:center;
  padding:.14rem .45rem;border-radius:999px;font-size:.78rem;font-weight:600;
}}
.pill-pass{{background:var(--green-soft);color:var(--green)}}
.pill-fail{{background:var(--amber-soft);color:var(--amber)}}
.pill-err{{background:var(--red-soft);color:var(--red)}}
.pill-err.is-zero{{background:transparent;color:var(--text-faint);font-weight:500}}

td small{{
  display:inline-block;margin-left:.25rem;padding:.08rem .35rem;border-radius:5px;
  background:var(--surface-2);border:1px solid var(--border);color:var(--text-muted);
  font-size:.68rem;font-weight:600;vertical-align:middle;
}}

.bar{{min-width:132px;white-space:nowrap}}
.bar-track{{
  display:inline-block;width:68px;height:8px;background:var(--surface-2);
  border-radius:999px;vertical-align:middle;margin-right:.45rem;overflow:hidden;
}}
.bar-track i{{
  display:block;height:100%;border-radius:999px;
  background:linear-gradient(90deg,var(--accent),var(--green));
}}
.bar b{{font-variant-numeric:tabular-nums;font-size:.84rem}}

/* Mobile card view */
.cards-wrap{{display:none;padding:.85rem;gap:.75rem;flex-direction:column}}
.run-card{{
  background:var(--bg-elev);border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:.9rem;display:flex;flex-direction:column;gap:.7rem;
}}
.run-card-top{{display:flex;align-items:center;gap:.65rem}}
.run-card-title{{min-width:0;flex:1}}
.run-card-title a{{display:block;font-weight:700;color:var(--text);font-size:.95rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.run-card-title .m{{font-size:.76rem}}
.run-card-score{{text-align:right;flex-shrink:0}}
.run-card-score strong{{display:block;font-size:1.05rem;font-variant-numeric:tabular-nums;color:var(--green)}}
.run-card-score span{{font-size:.75rem;color:var(--text-muted)}}
.run-card-grid{{
  display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.45rem;
}}
.metric-box{{
  background:var(--surface-2);border-radius:8px;padding:.45rem .55rem;
}}
.metric-box .k{{font-size:.68rem;text-transform:uppercase;letter-spacing:.04em;color:var(--text-muted)}}
.metric-box .v{{font-size:.85rem;font-weight:600;font-variant-numeric:tabular-nums;margin-top:.12rem}}
.run-card-bar{{display:flex;align-items:center;gap:.6rem}}
.run-card-bar .bar-track{{flex:1;width:auto;margin:0;height:7px}}

/* Methodology drawer */
details.notes{{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:.75rem 1rem;color:var(--text-muted);font-size:.84rem;
}}
details.notes summary{{
  cursor:pointer;font-weight:600;color:var(--text);list-style:none;
  display:flex;align-items:center;justify-content:space-between;
}}
details.notes summary::-webkit-details-marker{{display:none}}
details.notes p{{margin:.65rem 0 0;line-height:1.6}}

.empty-state{{
  display:none;padding:2.2rem 1rem;text-align:center;color:var(--text-muted);
}}

/* Mobile sort bar (shown in card view) */
.mobile-sort{{display:none;align-items:center;gap:.45rem}}
.mobile-sort select{{
  background:var(--surface-2);color:var(--text);border:1px solid var(--border);
  border-radius:999px;padding:.38rem .75rem;font:600 .78rem/1 var(--font-sans);
}}

/* View mode overrides */
body.view-cards .table-wrap{{display:none}}
body.view-cards .cards-wrap{{display:flex}}
body.view-cards .mobile-sort{{display:flex}}
body.view-table .table-wrap{{display:block}}
body.view-table .cards-wrap{{display:none}}

@media (max-width:960px){{
  .kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}
}}
@media (max-width:640px){{
  .page{{padding:1rem .85rem 2.2rem}}
  .brand h1{{font-size:1.25rem}}
  .kpis{{grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem}}
  .kpi{{padding:.75rem .85rem}}
  .kpi-val{{font-size:1.12rem}}
  #chart{{min-width:900px}}
  #chart{{height:380px}}
  .run-cell{{min-width:0;max-width:min(240px,60vw)}}
  .run-cell a,.run-cell .m{{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
  .search-box{{max-width:none;flex:1 1 100%}}
}}
/* Narrow screens (<800px): tighter table so more metrics fit. The rank and run
   columns stay sticky; the remaining columns scroll horizontally. Logos and the
   model sub-line are dropped here; run names wrap instead of truncating. */
@media (max-width:800px){{
  :root{{--rank-w:1.9rem}}
  #t{{min-width:0}}
  #t th,#t td{{padding:.45rem .3rem;font-size:.78rem}}
  #t thead th{{font-size:.6rem;letter-spacing:.02em;line-height:1.2;padding:.5rem .3rem}}
  #t thead th.n{{max-width:none}}
  .th-long{{display:none}}
  .th-short{{display:inline}}
  #t thead th .sort-ind{{margin-left:.12rem;font-size:.6rem}}
  #t th:nth-child(1),#t td:nth-child(1){{padding:.45rem .15rem}}
  #t th:last-child,#t td:last-child{{padding-right:.6rem}}
  #t .rank-badge{{min-width:1.35rem;height:1.35rem;padding:0 .2rem;font-size:.66rem}}
  #t .run-cell{{min-width:0;max-width:none;width:7.4rem;gap:0}}
  #t .run-logo{{display:none}}
  #t .run-meta a{{white-space:normal;overflow-wrap:anywhere;line-height:1.25;font-size:.8rem}}
  #t .run-meta .m{{display:none}}
  #t .pill{{min-width:1.5rem;padding:.1rem .25rem;font-size:.7rem}}
  #t .score-cell .d{{display:block;font-size:.68rem;margin-top:.1rem}}
  #t td small{{margin-left:0;margin-top:.15rem;padding:0 .25rem;font-size:.6rem;display:table}}
  #t .bar{{min-width:0}}
  #t .bar-track{{width:2.25rem;margin-right:.3rem}}
  #t .bar b{{font-size:.74rem}}
}}
</style></head><body>
<div class="page">
  <header class="topbar">
    <div class="brand">
      <h1>AD-100 Run Scores <span class="badge-suite">Leaderboard</span></h1>
      <p class="subtitle">Final score = challenge weight × partial score, {scale}.</p>
    </div>
    <div class="top-actions">
      <a class="btn btn-primary" href="{TRAJECTORIES_FILE}">
        <svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 2v12h12"/><path d="M4.5 10l3-3.5 2.5 2L14 4.5"/></svg>
        Trajectories &rarr;
      </a>
      <a class="btn" href="{CHALLENGES_FILE}">
        <svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2.5" width="12" height="3" rx="1"/><rect x="2" y="7" width="12" height="3" rx="1"/><rect x="2" y="11.5" width="8" height="2.5" rx="1"/></svg>
        Challenges &rarr;
      </a>
      <button class="btn btn-icon" id="themeBtn" type="button" title="Toggle light/dark theme" aria-label="Toggle theme">
        <svg id="themeIcon" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.5 10.2A5.8 5.8 0 0 1 5.8 2.5a6 6 0 1 0 7.7 7.7z"/></svg>
        <span id="themeLabel">Light</span>
      </button>
    </div>
  </header>

  <section class="kpis" aria-label="Summary highlights">
    <div class="kpi">
      <div class="kpi-label">Top Run</div>
      <div class="kpi-val accent">{top_score} <span class="d">({top_pct})</span></div>
      <div class="kpi-sub"><a href="{top_href}">{top_name}</a></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Listed Runs</div>
      <div class="kpi-val">{total_runs}</div>
      <div class="kpi-sub">Up to {max_challenges} challenges per run</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Best Speed Efficiency</div>
      <div class="kpi-val">{fastest_val} <span class="d">pts/s</span></div>
      <div class="kpi-sub">{fastest_name}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Best Token Efficiency</div>
      <div class="kpi-val">{tok_val} <span class="d">pts/1k</span></div>
      <div class="kpi-sub">{tok_name}</div>
    </div>
  </section>

  <section class="panel" aria-label="Score chart">
    <div class="panel-head">
      <div>
        <div class="panel-title">Run Comparison Chart</div>
        <div class="panel-hint">Click any bar or label to open that run's full report. Syncs with filters &amp; sorting.</div>
      </div>
      <div class="seg" id="metricSeg" role="tablist" aria-label="Chart metric">
        <button type="button" class="active" data-metric="5" data-title="Final score" data-fmt="1">Final Score</button>
        <button type="button" data-metric="10" data-title="% of max" data-fmt="1">% of Max</button>
        <button type="button" data-metric="2" data-title="Passed tasks" data-fmt="0">Passed</button>
        <button type="button" data-metric="8" data-title="Points / agent wall s" data-fmt="3">Pts / s</button>
        <button type="button" data-metric="9" data-title="Points / 1k output tokens" data-fmt="3">Pts / 1k tok</button>
      </div>
    </div>
    <div class="chart-wrap"><div id="chart"></div></div>
  </section>

  <section class="panel" aria-label="Leaderboard table">
    <div class="toolbar">
      <div class="search-box">
        <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="7" cy="7" r="4.8"/><path d="M11 11l3 3"/></svg>
        <input id="searchInput" type="search" placeholder="Filter runs or models…" autocomplete="off" aria-label="Filter runs or models">
      </div>
      <div class="toolbar-right">
        <div class="chip-row" id="filterChips" role="group" aria-label="Quick filters">
          <button type="button" class="chip active" data-filter="all">All</button>
          <button type="button" class="chip" data-filter="full">Full Suite</button>
          <button type="button" class="chip" data-filter="standard">Standard</button>
          <button type="button" class="chip" data-filter="mixed">Mixed / Legacy</button>
        </div>
        <div class="mobile-sort">
          <select id="mobileSort" aria-label="Sort runs">
            <option value="5">Sort: Final score</option>
            <option value="10">Sort: % of max</option>
            <option value="2">Sort: Passed</option>
            <option value="8">Sort: Pts / s</option>
            <option value="9">Sort: Pts / 1k tok</option>
            <option value="7">Sort: Avg wall time</option>
            <option value="6">Sort: Avg context</option>
            <option value="1">Sort: Run name</option>
          </select>
        </div>
        <div class="seg" id="viewSeg" role="group" aria-label="Layout mode">
          <button type="button" data-view="table" class="active" title="Table view">Table</button>
          <button type="button" data-view="cards" title="Card view">Cards</button>
        </div>
        <span class="result-count" id="resultCount">{total_runs} / {total_runs}</span>
      </div>
    </div>

    <div class="table-fade" id="tableFade"><div class="table-wrap" id="tableWrap"><table id="t"><thead><tr><th>#</th><th class="run-col">Run</th><th class="n"><span class="th-long">Passed</span><span class="th-short">Pass</span></th><th class="n"><span class="th-long">Failed</span><span class="th-short">Fail</span></th><th class="n"><span class="th-long">Error</span><span class="th-short">Err</span></th><th class="n sort-active">Final score<span class="sort-ind">▼</span></th><th class="n"><span class="th-long">Avg context footprint/task</span><span class="th-short">Avg ctx</span></th><th class="n"><span class="th-long">Avg agent wall time/task</span><span class="th-short">Avg time</span></th><th class="n"><span class="th-long">Points / agent wall s</span><span class="th-short">Pts / s</span></th><th class="n"><span class="th-long">Points / 1k recorded output tokens</span><span class="th-short">Pts / 1k tok</span></th><th>% of max</th></tr></thead>
<tbody>
{chr(10).join(body)}
</tbody></table></div></div>
    <div class="cards-wrap" id="cards"></div>
    <div class="empty-state" id="emptyState">No runs match the current search or filter.</div>
  </section>

  <details class="notes">
    <summary>Scoring &amp; efficiency notes <span>▾</span></summary>
    <p>Click any column header to sort. Efficiency divides points by total agent wall time or recorded output tokens over the same tasks. Mixed rows combine attempts outside the original protocol. Legacy rows use the fixed historical 78-task weights and may combine settings. Runs tagged errors contain attempts that ended in infrastructure failures; their efficiency ratios are withheld. Context footprint is a separate estimate. Hover over a ratio cell for task and suite details.</p>
  </details>
</div>

<script src="plotly-cartesian-4.3.0.min.js"></script>
<script>
const tb=document.querySelector('tbody'),ths=[...document.querySelectorAll('th')];
const gd=document.getElementById('chart');
const cardsEl=document.getElementById('cards');
const emptyEl=document.getElementById('emptyState');
const tableWrap=document.getElementById('tableWrap');
const tableFade=document.getElementById('tableFade');
const countEl=document.getElementById('resultCount');
const searchInput=document.getElementById('searchInput');
const mobileSort=document.getElementById('mobileSort');
let last=5,dir=-1,cur=null;
let chartMetric=5,chartTitle='Final score',chartFmt=1;
let activeFilter='all',searchTerm='';
const maxChallenges={max_challenges};

function cssVar(name){{return getComputedStyle(document.documentElement).getPropertyValue(name).trim();}}

// Theme toggle (persisted in localStorage, respects prefers-color-scheme on first visit)
(function initTheme(){{
  const saved=localStorage.getItem('ad100-theme');
  const pref=window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';
  applyTheme(saved||pref,false);
}})();
function applyTheme(theme,redraw=true){{
  document.documentElement.setAttribute('data-theme',theme);
  const lbl=document.getElementById('themeLabel');
  if(lbl)lbl.textContent=theme==='dark'?'Light':'Dark';
  try{{localStorage.setItem('ad100-theme',theme);}}catch(e){{}}
  if(redraw)draw();
}}
document.getElementById('themeBtn').addEventListener('click',()=>{{
  const curTheme=document.documentElement.getAttribute('data-theme')||'dark';
  applyTheme(curTheme==='dark'?'light':'dark',true);
}});

// View toggle (auto-cards on narrow screens unless user explicitly chose)
function setView(mode,persist=true){{
  document.body.classList.toggle('view-cards',mode==='cards');
  document.body.classList.toggle('view-table',mode==='table');
  document.querySelectorAll('#viewSeg button').forEach(b=>b.classList.toggle('active',b.dataset.view===mode));
  if(persist)try{{localStorage.setItem('ad100-view',mode);}}catch(e){{}}
  updateScrollHint();
}}
(function initView(){{
  const saved=localStorage.getItem('ad100-view');
  const def=window.innerWidth<=640?'cards':'table';
  setView(saved||def,false);
}})();
document.querySelectorAll('#viewSeg button').forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view,true)));

// Show the right-edge fade only while there are columns off-screen to the right.
function updateScrollHint(){{
  const more=tableWrap.scrollLeft+tableWrap.clientWidth<tableWrap.scrollWidth-2;
  tableFade.classList.toggle('has-more',more);
}}
tableWrap.addEventListener('scroll',updateScrollHint,{{passive:true}});
window.addEventListener('resize',updateScrollHint);

function visibleRows(){{
  return [...tb.rows].filter(r=>!r.classList.contains('is-hidden'));
}}

function fmtNum(v,dec){{
  if(v===-1||v===null||v===undefined||Number.isNaN(v))return '—';
  return Number(v).toFixed(dec);
}}
function fmtCompact(v){{
  if(v===-1||v===null||v===undefined)return '—';
  if(v>=1e6)return (v/1e6).toFixed(1)+'M';
  if(v>=1e4)return (v/1e3).toFixed(1)+'k';
  return String(Math.round(v));
}}

function renderCards(){{
  const rows=visibleRows();
  cardsEl.innerHTML='';
  rows.forEach((r,idx)=>{{
    const d=JSON.parse(r.dataset.s);
    const maxP=r.dataset.max||'';
    const sub=r.dataset.sub||'';
    const rank=d[0];
    const rankCls=rank<=3?' rank-'+rank:'';
    const card=document.createElement('article');
    card.className='run-card';
    card.innerHTML=`
      <div class="run-card-top">
        <span class="rank-badge${{rankCls}}">${{rank}}</span>
        <img class="run-logo" src="assets/${{d[11]}}" width="32" height="32" alt="">
        <div class="run-card-title">
          <a href="${{d[12]}}">${{d[1].replace(/</g,'&lt;')}}</a>
          <div class="m">${{sub.replace(/</g,'&lt;')}}</div>
        </div>
        <div class="run-card-score">
          <strong>${{d[5].toFixed(2)}}</strong>
          <span>/ ${{maxP}}</span>
        </div>
      </div>
      <div class="run-card-bar">
        <div class="bar-track"><i style="width:${{Math.min(100,Math.max(0,d[10]))}}%"></i></div>
        <b>${{d[10].toFixed(1)}}%</b>
      </div>
      <div class="run-card-grid">
        <div class="metric-box"><div class="k">Pass / Fail / Err</div><div class="v">${{d[2]}} / ${{d[3]}} / ${{d[4]}}</div></div>
        <div class="metric-box"><div class="k">Avg Context</div><div class="v">${{fmtCompact(d[6])}}</div></div>
        <div class="metric-box"><div class="k">Avg Time</div><div class="v">${{d[7]===-1?'—':fmtCompact(d[7])+'s'}}</div></div>
        <div class="metric-box"><div class="k">Pts / Wall s</div><div class="v">${{fmtNum(d[8],3)}}</div></div>
        <div class="metric-box"><div class="k">Pts / 1k Tok</div><div class="v">${{fmtNum(d[9],3)}}</div></div>
        <div class="metric-box"><div class="k">Challenges</div><div class="v">${{r.dataset.challenges||'—'}}</div></div>
      </div>`;
    cardsEl.appendChild(card);
  }});
}}

// One 16px logo under each bar, between the axis line and the tick labels
// (ticklabelstandoff reserves that band; the vendored cartesian build has
// no tickpadding). Plot-area bottom is _size.t+_size.h. Re-run on every
// plotly render -- initial, table-sort redraws, responsive resizes -- so
// the icons track the bars; fixedrange keeps the axes static meanwhile.
function placeIcons(){{
  const L=gd._fullLayout;
  gd.querySelectorAll('.bar-icon').forEach(e=>e.remove());
  if(!L||!L._size||!cur||!cur.length)return;
  const step=L._size.w/cur.length;
  cur.forEach((d,i)=>{{
    const el=document.createElement('div');
    el.className='bar-icon';
    el.style.left=(L._size.l+(i+.5)*step-8)+'px';
    el.style.top=(L._size.t+L._size.h+3)+'px';
    const img=document.createElement('img');
    img.src='assets/'+d[11];img.width=16;img.height=16;img.alt='';
    el.appendChild(img);
    gd.appendChild(el);
  }});
}}
// One <a> link per bar covering the bar and its rotated tick label band, so
// clicking either the bar or the label opens that run's results page. The
// label band is the x-axis bottom margin (expanded by automargin for the
// rotated labels). d[12] is the run's results filename from data-s.
function placeLinks(){{
  const L=gd._fullLayout;
  gd.querySelectorAll('.bar-link').forEach(e=>e.remove());
  if(!L||!L._size||!cur||!cur.length)return;
  const step=L._size.w/cur.length;
  const band=L._size.b||0;
  cur.forEach((d,i)=>{{
    const a=document.createElement('a');
    a.className='bar-link';a.href=d[12];a.title=d[1];
    a.style.left=(L._size.l+(i+.5)*step-step/2)+'px';
    a.style.width=step+'px';
    a.style.top=(L._size.t)+'px';
    a.style.height=(L._size.h+band)+'px';
    gd.appendChild(a);
  }});
}}
function draw(){{
  const rs=visibleRows().map(r=>JSON.parse(r.dataset.s));
  cur=rs;
  if(!rs.length){{
    Plotly.purge(gd);
    gd.querySelectorAll('.bar-icon,.bar-link').forEach(e=>e.remove());
    return;
  }}
  const vals=rs.map(d=>d[chartMetric]<0?0:d[chartMetric]);
  const lo=Math.min(0,...vals),hi=Math.max(...vals,0.001);
  const bg=cssVar('--surface')||'#131b27';
  const fg=cssVar('--text')||'#edf2f7';
  const grid=cssVar('--border-subtle')||'#1b2535';
  const barColor=chartMetric===5||chartMetric===10?cssVar('--green'):cssVar('--accent');
  // gd.on only exists after the first render, so subscribe there (once);
  // plotly_afterplot then covers sort redraws and responsive resizes.
  Plotly.react('chart',[{{type:'bar',x:rs.map((_,i)=>i),y:vals,
    marker:{{color:barColor,line:{{width:0}}}},
    text:rs.map(d=>d[chartMetric]<0?'—':d[chartMetric].toFixed(chartFmt)),
    textposition:'outside',cliponaxis:false,
    customdata:rs.map(d=>d[1]),
    hovertemplate:'%{{customdata}}<br>score %{{y:.2f}}<extra></extra>'}}],
    {{paper_bgcolor:bg,plot_bgcolor:bg,font:{{color:fg,family:cssVar('--font-sans')}},
     margin:{{t:28,l:56,r:14,b:10}},
     xaxis:{{tickangle:-90,automargin:true,type:'linear',tickvals:rs.map((_,i)=>i),
       ticktext:rs.map(d=>d[1]),range:[-0.5,rs.length-0.5],ticklabelstandoff:18,fixedrange:true}},
     yaxis:{{title:chartTitle,gridcolor:grid,zerolinecolor:grid,range:[lo,hi+(hi-lo)*.12],fixedrange:true}}}},
    {{displayModeBar:false,responsive:true}})
    .then(()=>{{
      if(!gd._iconsSub){{gd._iconsSub=true;gd.on('plotly_afterplot',()=>{{placeIcons();placeLinks();}});}}
      placeIcons();placeLinks();
    }});
}}

function applyFilters(){{
  let shown=0,total=tb.rows.length;
  [...tb.rows].forEach(r=>{{
    const matchText=!searchTerm||(r.dataset.search||'').includes(searchTerm);
    const basis=r.dataset.basis||'standard';
    const ch=Number(r.dataset.challenges||0);
    let matchChip=true;
    if(activeFilter==='full')matchChip=maxChallenges>0&&ch>=maxChallenges;
    else if(activeFilter==='standard')matchChip=basis==='standard';
    else if(activeFilter==='mixed')matchChip=basis==='mixed'||basis==='legacy';
    const ok=matchText&&matchChip;
    r.classList.toggle('is-hidden',!ok);
    if(ok)shown++;
  }});
  countEl.textContent=`${{shown}} / ${{total}}`;
  updateScrollHint();
  emptyEl.style.display=shown?'none':'block';
  renderCards();
  draw();
}}

searchInput.addEventListener('input',e=>{{
  searchTerm=e.target.value.trim().toLowerCase();
  applyFilters();
}});

document.querySelectorAll('#filterChips .chip').forEach(btn=>btn.addEventListener('click',()=>{{
  document.querySelectorAll('#filterChips .chip').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  activeFilter=btn.dataset.filter;
  applyFilters();
}}));

document.querySelectorAll('#metricSeg button').forEach(btn=>btn.addEventListener('click',()=>{{
  document.querySelectorAll('#metricSeg button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  chartMetric=Number(btn.dataset.metric);
  chartTitle=btn.dataset.title;
  chartFmt=Number(btn.dataset.fmt);
  draw();
}}));

const nat=new Intl.Collator(undefined,{{numeric:true,sensitivity:'base'}});
function sortByColumn(i,forceDir){{
  dir=(forceDir!==undefined)?forceDir:((last===i)?-dir:(i===1?1:-1));
  last=i;
  const rs=[...tb.rows].map(r=>({{r,d:JSON.parse(r.dataset.s)}}));
  rs.sort((a,b)=>{{const x=a.d[i],y=b.d[i];return (typeof x==='string'?nat.compare(x,y):x-y)*dir}});
  rs.forEach(o=>tb.appendChild(o.r));
  ths.forEach((th,idx)=>{{
    th.classList.toggle('sort-active',idx===i);
    const old=th.querySelector('.sort-ind');
    if(old)old.remove();
    if(idx===i){{
      const sp=document.createElement('span');
      sp.className='sort-ind';
      sp.textContent=dir>0?'▲':'▼';
      th.appendChild(sp);
    }}
  }});
  if(mobileSort&&[...mobileSort.options].some(o=>Number(o.value)===i))mobileSort.value=String(i);
  renderCards();
  draw();
}}
ths.forEach((th,i)=>th.addEventListener('click',()=>sortByColumn(i)));
mobileSort.addEventListener('change',e=>{{
  const idx=Number(e.target.value);
  sortByColumn(idx,idx===1?1:-1);
}});

applyFilters();
</script></body></html>"""


def render_trajectories(rows: list, reports: dict) -> str:
    """Render the trajectories page for the runs listed in the index."""
    runs = [{"label": r["title"] or r["run_id"], "sub": r["subtitle"] or r["model"],
             "score": r["score"], "report": reports[r["run_id"]]} for r in rows]
    return trajectories.render_html(trajectories.build_series(runs),
                                    index_href=INDEX_FILE,
                                    challenges_href=CHALLENGES_FILE)


def render_challenges(rows: list, reports: dict) -> str:
    """Render the per-challenge breakdown page for the runs listed in the index."""
    runs = [{"label": r["title"] or r["run_id"], "sub": r["subtitle"] or r["model"],
             "logo": r.get("logo") or "", "artifact": r.get("artifact") or "",
             "score": r["score"], "report": reports[r["run_id"]]} for r in rows]
    return challenges_page.render_html(challenges_page.build_challenges(runs),
                                       index_href=INDEX_FILE,
                                       trajectories_href=TRAJECTORIES_FILE)


def ensure_plotly(summary_dir: str) -> None:
    """Copy the vendored plotly bundle into a custom --summary-dir; warn if absent."""
    target = os.path.join(summary_dir, trajectories.PLOTLY_BUNDLE)
    source = os.path.join(HERE, trajectories.PLOTLY_BUNDLE)
    if os.path.isfile(target):
        return
    if os.path.isfile(source):
        shutil.copyfile(source, target)
        print(f"copied {trajectories.PLOTLY_BUNDLE} into {summary_dir}")
    else:
        print(f"warning: {trajectories.PLOTLY_BUNDLE} not found; "
              f"{TRAJECTORIES_FILE} will not render", file=sys.stderr)


def ensure_assets(summary_dir: str) -> None:
    """Copy missing bundled logos into a custom summary directory."""
    source = Path(HERE) / "assets"
    target = Path(summary_dir) / "assets"
    if source.resolve() == target.resolve():
        return
    target.mkdir(parents=True, exist_ok=True)
    for asset in source.iterdir():
        if asset.is_file() and not (target / asset.name).exists():
            shutil.copyfile(asset, target / asset.name)


def main() -> int:
    """Update the summary artifacts and index from the runs directory."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--summary-dir", default=HERE)
    ap.add_argument("--challenges", type=Path, default=Path(ROOT) / "challenges",
                    help="challenge directory for rebuilding reports from live scores")
    ap.add_argument("--dry-run", action="store_true", help="show changes without writing")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="accept every new or updated run")
    ap.add_argument("--no-redact", action="store_true",
                    help="keep the prompt, logs, and task links (do not redact)")
    ap.add_argument("--original-weights", action="store_true",
                    help="score with the frozen weights recorded per run instead of "
                         "the current challenge manifest weights")
    args = ap.parse_args()
    # Redaction is the default; --no-redact opts out and keeps the sensitive parts.
    redact = not args.no_redact
    use_current_weights = not args.original_weights

    if not os.path.isdir(args.runs_dir):
        print(f"runs directory not found: {args.runs_dir}", file=sys.stderr)
        return 2
    if not args.dry_run:
        os.makedirs(args.summary_dir, exist_ok=True)

    runs = discover_runs(args.runs_dir)
    if not runs:
        print(f"no runs with scores.json or report.json under {args.runs_dir}")
        return 1
    reports, digests = {}, {}
    for run_id, run_dir in runs:
        try:
            data, raw = load_report(run_dir, args.challenges,
                                    use_current_weights=use_current_weights)
        except (OSError, ValueError) as exc:
            print(f"{run_id}: cannot load run data: {exc}", file=sys.stderr)
            return 2
        # Read the title separately because it may have changed since the report.
        model = (data.get("model") or {}).get("name") or "unknown"
        title, title_bytes = title_for_summary(run_dir, run_id, model)
        if title:
            data["title"] = title
        reports[run_id] = data
        digests[run_id] = hashlib.sha256(raw + title_bytes).hexdigest()

    mapping = load_map(args.summary_dir)
    if not os.path.exists(os.path.join(args.summary_dir, MAP_FILE)):
        seed_mapping(runs, reports, mapping, args.summary_dir)
    taken = {v["file"] for v in mapping.values()} | existing_artifacts(args.summary_dir)

    mode = "yes" if args.yes else ("ask" if sys.stdin.isatty() else "skip")
    if mode == "skip":
        print("non-interactive session: pass --yes to accept new or updated runs")

    rendered = 0
    index_rows = []
    skipped = []

    for run_id, run_dir in runs:
        totals = read_totals(reports[run_id], run_id)
        entry = mapping.get(run_id)
        name = entry["file"] if entry else None
        # A missing stored page is treated as stale even when the map still
        # matches, so deleting artifacts restores them on the next pass.
        up_to_date = (entry is not None and entry["digest"] == digests[run_id]
                      and entry["redacted"] == redact
                      and os.path.isfile(os.path.join(args.summary_dir, entry["file"])))
        if up_to_date:
            totals["artifact"] = entry["file"]
            index_rows.append(totals)
            continue

        state = "updated" if name else "new"
        if not name:
            name = unique_name(propose_filename(totals["model"], run_id), taken)

        chosen = confirm_run(run_id, state, name, mode)
        while chosen is not None and chosen in taken and chosen != name:
            print(f"  {chosen} is already used by another run")
            chosen = ask_name(f"  choose another filename for {run_id}")

        if chosen is None:
            skipped.append(run_id)
            print(f"  skipped; {run_id} not added to the summary")
            # A declined update stays listed in the index; its row keeps
            # linking the previous stored page.
            if state == "updated":
                totals["artifact"] = name
                index_rows.append(totals)
            continue

        name = chosen
        totals["artifact"] = name
        previous = entry["file"] if entry else None
        if previous and previous != name:
            old = os.path.join(args.summary_dir, previous)
            if os.path.isfile(old):
                if args.dry_run:
                    print(f"  dry run: would remove stale artifact {previous}")
                else:
                    os.remove(old)
                    print(f"  removed stale artifact {previous}")

        if args.dry_run:
            print(f"  dry run: would re-render {run_id} -> {name}")
        else:
            page = report.render_html(reports[run_id], Path(run_dir),
                                      link_base=f"../runs/{run_id}/",
                                      redact=redact)
            report.atomic_write(Path(args.summary_dir) / name, page)
            print(f"  wrote {name}")

        mapping[run_id] = {"file": name, "digest": digests[run_id],
                           "redacted": redact}
        taken.add(name)
        index_rows.append(totals)
        rendered += 1

    if args.dry_run:
        print(f"\ndry run: {rendered} run(s) would change the summary; "
              f"{INDEX_FILE}, {TRAJECTORIES_FILE}, and {CHALLENGES_FILE} not rewritten")
    else:
        # Render all pages before writing anything, so a failure leaves the
        # map and generated pages consistent with each other.
        index_page = render_index(index_rows)
        trajectories_page = render_trajectories(index_rows, reports)
        challenges_html = render_challenges(index_rows, reports)
        save_map(args.summary_dir, mapping)
        report.atomic_write(Path(args.summary_dir) / INDEX_FILE, index_page)
        ensure_plotly(args.summary_dir)
        ensure_assets(args.summary_dir)
        report.atomic_write(Path(args.summary_dir) / TRAJECTORIES_FILE, trajectories_page)
        report.atomic_write(Path(args.summary_dir) / CHALLENGES_FILE, challenges_html)
        print(f"\nrendered {rendered} run report(s); rewrote {INDEX_FILE} with "
              f"{len(index_rows)} rows, {TRAJECTORIES_FILE}, and {CHALLENGES_FILE}")

    if skipped:
        print("skipped: " + ", ".join(skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
