"""Render the main-paper RQ1 and RQ2 figures from a ``main_paper`` results tree.

    python -m experiments.visualization.main_paper [--results data/results/main/main_paper] [--out data/figures]

Inputs (one CSV per cell, one row per episode, named ``{label}__{task}__v{V}_s{s}__H{H}.csv``):

* ``{results}/cells/``: quality. Uses ``ord_sr`` (OC) and ``seed``.
* ``{results}/timing/cells/``: timing on the same cells. Uses ``build_ms``, ``predict_ms``
  and ``warmup``; warmup episodes are excluded. ``--time-includes-abstraction`` adds the
  separately recorded ``abstraction_ms`` for runs that split abstraction from materialization.
  Current RecPo and SC runs include abstraction in ``build_ms``.

K comes from the task name (``baseline_k33`` is shown as K = 32). V, the number of views,
comes from the cell name and is checked against the view configuration JSON. Every point weights its cells equally.

Outputs under ``{out}/main_paper/``:

* ``rq1/``: ``oc`` and ``time`` bars (mean OC and build + predict ms per method) and the
  ``frontier_k`` / ``frontier_v`` OC-time panels.
* ``rq2/``: one panel per method (``SR``, ``SSR``, ``SC``, ``RecPo``): build (dark) and
  predict (light) ms bars vs H on a shared time axis, with the OC line and its ±1 config-SD band.

Each directory holds PNG/PDF pairs and ``panel_data.csv`` with the plotted values.
``completion_seed_sd_pct`` measures variation across evaluation-seed means.
The RQ2 band uses ``completion_config_sd_pct``, the SD across cell means at each H.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ROOT / "experiments/configs/views/object_factor"
CELL = re.compile(r"(?P<label>.+?)__.*?_k(?P<k>\d+)__v(?P<v>\d+)_s(?P<s>\d+)__H(?P<H>\d+)\.csv")

METHODS = ("SR", "SSR", "SC", "RecPo")
COLORS = {"SR": "#BDBDBD", "SSR": "#6E6E6E", "SC": "#C9A227", "RecPo": "#2E7A3A"}
MARKERS = {"SR": "^", "SSR": "v", "SC": "s", "RecPo": "D"}
BG = "#FBFBFB"
C_PREDICT, C_BUILD, C_OC, C_AX = "#C5C5C5", "#8A8A8A", "#0F6E56", "#2F2F2F"
C_GRID = (0.55, 0.54, 0.51, 0.25)
TIME_YMAX_MS = 10.0  # minimum upper limit of the shared RQ2 time axis


# ── loading ─────────────────────────────────────────────────────────


def read_cells(directory: Path) -> dict[tuple, list[dict]]:
    """Episode rows per cell key ``(label, K, V, s, H)``."""
    cells = {}
    for path in sorted(directory.glob("*.csv")):
        match = CELL.fullmatch(path.name)
        if match is None:
            raise ValueError(f"unexpected cell file name: {path.name}")
        k = int(match["k"])
        key = (match["label"], 32 if k == 33 else k, int(match["v"]), int(match["s"]), int(match["H"]))
        with path.open(newline="") as f:
            cells[key] = list(csv.DictReader(f))
    return cells


def load(results: Path, include_abstraction: bool = False) -> list[dict]:
    """One record per cell: OC mean, per-seed OC means, V and timing means.

    With ``include_abstraction``, add the CSV's separately timed abstraction interval.
    """
    quality = read_cells(results / "cells")
    timing = read_cells(results / "timing" / "cells")
    if set(quality) != set(timing):
        raise ValueError(f"quality and timing grids differ: {len(set(quality) ^ set(timing))} cells")
    checked = set()
    records = []
    for key, episodes in quality.items():
        label, k, v, s, h = key
        if (v, s) not in checked:
            count = len(json.loads((VIEWS / f"v{v}_s{s}.json").read_text()))
            if count != v:
                raise ValueError(f"v{v}_s{s}.json holds {count} views, not {v}")
            checked.add((v, s))
        by_seed = defaultdict(list)
        for e in episodes:
            by_seed[int(e["seed"])].append(float(e["ord_sr"]))
        timed = [e for e in timing[key] if int(e["warmup"]) == 0]
        if not episodes or not timed:
            raise ValueError(f"empty cell: {key}")
        if include_abstraction and "abstraction_ms" not in timed[0]:
            raise ValueError(f"timing cell {key} has no abstraction_ms; rerun the timing pass")
        abstraction = (statistics.mean(float(e["abstraction_ms"]) for e in timed)
                       if include_abstraction else 0.0)
        build = abstraction + statistics.mean(float(e["build_ms"]) for e in timed)
        predict = statistics.mean(float(e["predict_ms"]) for e in timed)
        records.append({"algo": label, "K": k, "V": v, "H": h,
                         "oc": statistics.mean(float(e["ord_sr"]) for e in episodes),
                         "seed_oc": {seed: statistics.mean(v) for seed, v in by_seed.items()},
                         "episodes": len(episodes), "samples": len(timed),
                         "build_ms": build, "predict_ms": predict, "time_ms": build + predict})
    return records


def sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(cells: list[dict]) -> dict:
    """Equal-cell means over ``cells``; OC in percent."""
    seeds = sorted(set.intersection(*(set(c["seed_oc"]) for c in cells)))
    seed_means = [statistics.mean(c["seed_oc"][s] for c in cells) for s in seeds]
    return {"completion_mean_pct": 100 * statistics.mean(c["oc"] for c in cells),
            "completion_seed_sd_pct": 100 * sd(seed_means),
            "quality_cells": len(cells), "quality_episodes": sum(c["episodes"] for c in cells),
            "timing_samples": sum(c["samples"] for c in cells),
            **{m: statistics.mean(c[m] for c in cells) for m in ("build_ms", "predict_ms", "time_ms")},
            "time_cell_sd_ms": sd([c["time_ms"] for c in cells])}


def panel_data(records: list[dict]) -> tuple[list[dict], list[dict]]:
    rq1, rq2 = [], []
    for algo in METHODS:
        own = [r for r in records if r["algo"] == algo]
        if not own:
            raise ValueError(f"no cells for {algo}")
        rq1.append({"panel": "headline", "algo": algo, "axis_value": "", **summarize(own)})
        for panel, axis in (("k", "K"), ("view", "V")):
            for value in sorted({r[axis] for r in own}):
                rq1.append({"panel": panel, "algo": algo, "axis_value": value,
                            **summarize([r for r in own if r[axis] == value])})
        for h in sorted({r["H"] for r in own}):
            cells = [r for r in own if r["H"] == h]
            rq2.append({"algo": algo, "H": h, **summarize(cells),
                        "completion_config_sd_pct": 100 * sd([c["oc"] for c in cells])})
    return rq1, rq2


# ── rendering ───────────────────────────────────────────────────────


def save(fig, directory: Path, stem: str, **kwargs) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{ext}", facecolor=fig.get_facecolor(), **kwargs)
    plt.close(fig)


def render_rq1(rows: list[dict], directory: Path) -> None:
    mpl.rcdefaults()
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                         "font.size": 12, "axes.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.major.width": 0.8,
                         "ytick.major.width": 0.8})
    heads = {r["algo"]: r for r in rows if r["panel"] == "headline"}
    for metric, stem, left in (("completion_mean_pct", "oc", 183.5), ("time_ms", "time", 132.5)):
        fig, ax = plt.subplots(figsize=(2214 / 160, 933 / 160))
        fig.subplots_adjust(left=left / 2214, right=2198.4 / 2214,
                            bottom=(933 - 840.8) / 933, top=(933 - 15.5) / 933)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        means = [heads[a][metric] for a in METHODS]
        ax.bar(range(4), means, width=0.62, color=[COLORS[a] for a in METHODS], zorder=3)
        ax.set_xticks(range(4), METHODS)
        ax.tick_params(axis="x", labelsize=28)
        ax.tick_params(axis="y", labelsize=36)
        ax.set_xlim(-0.6, 3.6)
        if stem == "oc":
            ax.set_ylim(0, 120)
            ax.set_yticks(range(0, 101, 20))
        else:
            ax.set_ylim(0, max(means) * 1.22)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.grid(True, color="#999999", alpha=0.08, linestyle="--")
        ax.set_axisbelow(True)
        save(fig, directory, stem, dpi=160)

    for panel, stem in (("k", "frontier_k"), ("view", "frontier_v")):
        fig, ax = plt.subplots(figsize=(1318 / 160, 935 / 160))
        fig.subplots_adjust(left=90.5 / 1318, right=1302.4 / 1318,
                            bottom=(935 - 871.8) / 935, top=(935 - 15.5) / 935)
        points = [r for r in rows if r["panel"] == panel]
        for algo in METHODS:
            curve = sorted((r for r in points if r["algo"] == algo), key=lambda r: r["axis_value"])
            xs = [r["time_ms"] for r in curve]
            ys = [r["completion_mean_pct"] for r in curve]
            ours = algo == "RecPo"
            if ours:
                ax.fill_between(xs, 0, ys, color="#E9F1EA", linewidth=0, zorder=1)
            ax.plot(xs, ys, color=COLORS[algo], linestyle="-" if ours else "--",
                    linewidth=2.4 if ours else 1.6, alpha=1 if ours else 0.7)
            ax.plot(xs, ys, linestyle="none", color=COLORS[algo], marker=MARKERS[algo],
                    markersize=13, markeredgecolor="#222222", markeredgewidth=0.9)
        xs = [r["time_ms"] for r in points]
        ax.set_xscale("log", base=2)  # times span over an order of magnitude
        lo, hi = min(xs) / 1.25, max(xs) * 1.25
        ax.xaxis.set_major_locator(FixedLocator(
            [2.0 ** e for e in range(math.floor(math.log2(lo)), math.ceil(math.log2(hi)) + 1)]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 105)
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(True, color="#999999", alpha=0.08, linestyle="--")
        save(fig, directory, stem, dpi=160)


def render_rq2(rows: list[dict], directory: Path) -> None:
    mpl.rcdefaults()
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                         "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2})
    # One time axis for every panel; raised only if a bar would not fit.
    ymax = max(TIME_YMAX_MS, max(r["time_ms"] for r in rows) * 1.05)
    for algo in METHODS:
        own = sorted((r for r in rows if r["algo"] == algo), key=lambda r: r["H"])
        x = np.arange(len(own), dtype=float)
        build = np.array([r["build_ms"] for r in own])
        oc = np.array([r["completion_mean_pct"] / 100 for r in own])
        band = np.array([r["completion_config_sd_pct"] / 100 for r in own])

        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        ax.bar(x, build, width=0.82, color=C_BUILD, edgecolor="none", zorder=2)
        ax.bar(x, [r["predict_ms"] for r in own], bottom=build, width=0.82, color=C_PREDICT,
               edgecolor="none", zorder=2)
        ax.set_xticks(x, [str(r["H"]) for r in own])
        ax.set_xlim(-0.55, len(own) - 0.45)
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="both", colors=C_AX, labelsize=16)
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.5)
        ax.set_axisbelow(True)

        right = ax.twinx()
        right.spines["top"].set_visible(False)
        right.fill_between(x, np.clip(oc - band, 0, 1), np.clip(oc + band, 0, 1),
                           color=C_OC, alpha=0.18, edgecolor="none", zorder=4)
        line, = right.plot(x, oc, color=C_OC, marker="o", markersize=6.5, linewidth=2.4,
                           markeredgecolor="white", markeredgewidth=1.2, zorder=5)
        line.set_path_effects([pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()])
        right.set_ylim(-0.02, 1.05)
        right.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        right.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
        right.tick_params(axis="y", colors=C_OC, labelsize=13)
        right.spines["right"].set_color(C_OC)
        fig.tight_layout()
        save(fig, directory, algo, dpi=200, bbox_inches="tight", pad_inches=0.05)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "data/results/main/main_paper")
    ap.add_argument("--out", type=Path, default=ROOT / "data/figures")
    ap.add_argument("--time-includes-abstraction", action="store_true",
                    help="count task-query abstraction in the materialization time")
    args = ap.parse_args()
    render(args.results, args.out, time_includes_abstraction=args.time_includes_abstraction)


def render(results: Path, out: Path, *, time_includes_abstraction: bool = False) -> None:
    """Write the RQ1 and RQ2 figures of a ``main_paper`` results tree under ``out/main_paper``.

    ``experiments.run`` calls this after a run whose config names this script in ``figures``.
    """
    rq1, rq2 = panel_data(load(results, time_includes_abstraction))
    for name, rows, draw in (("rq1", rq1, render_rq1), ("rq2", rq2, render_rq2)):
        directory = out / "main_paper" / name
        directory.mkdir(parents=True, exist_ok=True)
        write_csv(directory / "panel_data.csv", rows)
        draw(rows, directory)
        print(f"wrote {directory}")


if __name__ == "__main__":
    main()
