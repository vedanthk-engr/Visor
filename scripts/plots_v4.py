"""Plots of v4 for the report and the app, from files in results/v4 only. -> results/v4/plots/*.png

    python scripts/plots_v4.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R, OUT = Path("results/v4"), Path("results/v4/plots")
INK, MUTE, GRID = "#191919", "#666666", "#e7e7e7"
NAME = {"overhead_wrist": "Overhead + Wrist", "overhead_only": "Overhead only", "v3": "v3 with depth camera", "scripted": "Scripted, one camera", "scripted_wrist": "Scripted, two cameras"}
COL = {"overhead_wrist": "#257de0", "overhead_only": "#f47230"}
SUITE = {"gen": "Unseen scenes", "disturbance": "Disturbed on purpose", "wrist_critical": "Scenes that need a close look"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK, "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlesize": 11})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)


def save(f, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(f)
    print("wrote", OUT / name)


def overview(S: dict) -> None:
    f, ax = plt.subplots(1, 3, figsize=(12.6, 2.7), sharex=True)
    for a, (s, title) in zip(ax, SUITE.items()):
        d = S["suites"].get(s, {})
        vs = [v for v in NAME if v in d][::-1]
        for i, v in enumerate(vs):
            k, n = d[v]["success"], d[v]["n"]
            lo, hi = wilson(k, n)
            c = COL.get(v, "#9c9c9c")
            a.plot([lo, hi], [i, i], color=c, lw=2, alpha=0.55, solid_capstyle="round")
            a.plot(100 * k / n, i, "o", ms=9, color=c, mec="white", mew=1.5)
            a.text(104, i, f"{k}/{n}", va="center", color=INK, fontsize=10)
        a.set_yticks(range(len(vs)), [NAME[v] for v in vs])
        a.set_ylim(-0.6, len(vs) - 0.4)
        a.set_xlim(0, 103)
        a.set_xticks([0, 50, 100], ["0 %", "50 %", "100 %"])
        a.grid(axis="x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
        a.spines["left"].set_visible(False)
        a.set_title(title)
    f.supxlabel("Scenes with all three cubes in the right bin; lines show the 95 % interval", color=MUTE, fontsize=9.5, y=-0.07)
    f.tight_layout(w_pad=3)
    save(f, "modes_overview.png")


def categories(S: dict) -> None:
    for key, name, title in (("per_wrist", "modes_wrist_critical.png", "Scenes that need a close look, cubes sorted"), ("per_disturbance", "modes_disturbance.png", "Disturbed scenes, cubes sorted")):
        d = S.get(key) or {}
        if not d:
            continue
        cats = list(d["overhead_wrist"])
        f, a = plt.subplots(figsize=(10.5, 0.42 * len(cats) + 1.2))
        for i, c in enumerate(cats[::-1]):
            vals = {v: d[v][c]["cubes"] / (3 * d[v][c]["n"]) * 100 for v in ("scripted_wrist", "overhead_only", "overhead_wrist") if v in d}
            a.plot([min(vals.values()), max(vals.values())], [i, i], color=GRID, lw=3, zorder=1)
            for j, (v, x) in enumerate(vals.items()):
                a.plot(x, i + (j - 1) * 0.16, "o", ms=9, color=COL.get(v, "#9c9c9c"), mec="white", mew=1.5, zorder=3, label=NAME[v] if i == 0 else None)
        a.set_yticks(range(len(cats)), [c.replace("_", " ").capitalize() for c in cats[::-1]])
        a.set_xlim(-2, 103)
        a.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        a.grid(axis="x", color=GRID, lw=0.8)
        a.tick_params(length=0)
        a.spines["left"].set_visible(False)
        a.set_title(title, pad=28)
        a.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 1.0), handletextpad=0.2, labelcolor=MUTE)
        save(f, name)


def reliability() -> None:
    P = {m: next((p for p in (Path(f"checkpoints/frozen/v4/{m}/events.json"), Path(f"checkpoints/v4/{m}/events.json")) if p.exists()), None) for m in COL}
    P = {m: json.loads(p.read_text())["report"]["collision"] for m, p in P.items() if p}
    if not P:
        return
    f, ax = plt.subplots(1, len(P), figsize=(5.4 * len(P), 4.2), squeeze=False)
    for a, (m, r) in zip(ax[0], P.items()):
        a.plot([0, 100], [0, 100], color="#9c9c9c", lw=1, ls=(0, (4, 4)))
        for k, c, lab in (("raw", "#9dc8f7" if m == "overhead_wrist" else "#f9bd9d", "Network output"), ("calibrated", COL[m], "Calibrated")):
            b = [x for x in r[k]["bins"] if x["n"] >= 8]
            a.plot([100 * x["p"] for x in b], [100 * x["freq"] for x in b], "-o", color=c, lw=2, ms=7, mec="white", mew=1, label=lab)
        a.axvline(100 * r["veto"], color=MUTE, lw=1)
        a.text(100 * r["veto"] + 1.5, 97, "avoided from here", color=MUTE, fontsize=9, va="top")
        a.set(xlim=(0, 100), ylim=(0, 100), xlabel="Collision probability given by the model (%)", ylabel="Share that did collide (%)", title=NAME[m])
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.legend(frameon=False, loc="lower right", labelcolor=MUTE)
        a.text(0, -0.24, f"New episodes: {100 * r['recall']:.0f} % of real collisions avoided, {100 * r['false_veto']:.1f} % of harmless actions refused, AUROC {r['auroc']:.3f}",
               transform=a.transAxes, color=MUTE, fontsize=9)
    f.tight_layout(w_pad=3)
    save(f, "collision_calibration.png")


def finetuning() -> None:
    D = {}
    for m in COL:
        p = R / f"finetune_{m}.csv"
        if p.exists():
            D[m] = list(csv.DictReader(open(p, encoding="utf-8")))
    if not D:
        return
    f, ax = plt.subplots(1, len(D), figsize=(5.8 * len(D), 3.6), squeeze=False, sharey=True)
    for a, (m, rows) in zip(ax[0], D.items()):
        ys = [100 * int(r["success"]) / int(r["n"]) for r in rows]
        best = None
        for i, (r, y) in enumerate(zip(rows, ys)):
            ok = r["accepted"] == "yes"
            a.plot(i, y, "o", ms=9, color=COL[m] if ok else "white", mec=COL[m], mew=1.6, zorder=3)
            if ok:
                if best is not None:
                    a.plot([best[0], i], [best[1], y], color=COL[m], lw=2, zorder=2)
                best = (i, y)
        a.set_xticks(range(len(rows)), [r["name"] for r in rows], rotation=35, ha="right", fontsize=9)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_title(NAME[m] + ": filled = kept, empty = rejected")
        a.set_ylabel("Validation scenes sorted (%)")
    f.tight_layout(w_pad=3)
    save(f, "finetuning.png")


if __name__ == "__main__":
    p = R / "summary.json"
    if p.exists():
        S = json.loads(p.read_text())
        overview(S)
        categories(S)
    reliability()
    finetuning()
