"""Stage 12: freeze V.I.S.O.R. v3 and run the test sets exactly once.

    python scripts/evaluate_v3.py --freeze
    python scripts/evaluate_v3.py --run          # refuses if results/v3/eval_raw.json exists or a frozen file changed
    python scripts/evaluate_v3.py --tables_only  # rebuild tables and plots from eval_raw.json

Test scenes (never sampled before the freeze):
  gen       980000 + 100 k         25 scenes (5 standard, 5 layout, 5 lighting, 5 surface, 3 base relocation, 2 combined)
            full | scripted | alternative world model | v2 (v2's own code and frozen checkpoint, in a git worktree)
  ablation  983000 + 100 k         10 paired scenes, full vs prediction-disabled (same candidates, same budget)
  mock      984000 + 100 k         10 episodes through the hardware code path on Mock with random gaps, full | scripted
  disturb   985000 + 300 t + 100 k 8 types x 3 scenes, full | scripted | prediction-disabled
  no recalibration: the 5 gen scenes with a moved base (wiggle calibration only), reported separately.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_v2 import agg, paired  # noqa: E402
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.sim.disturb import TYPES  # noqa: E402

FROZEN, OUT, WT = Path("checkpoints/frozen/v3"), Path("results/v3"), Path(".v2_eval")
GEN = [("standard", 5), ("layout", 5), ("lighting", 5), ("surface", 5), ("base_relocation", 3), ("combined", 2)]
ABL = ["standard", "layout", "lighting", "surface", "base_relocation", "combined", "standard", "layout", "lighting", "combined"]
FILES = {"visor_wm.pt": "checkpoints/v3/default.pt", "alt_wm.pt": "checkpoints/v3/alt.pt", "touch.pt": "checkpoints/v3/touch.pt",
         "conformal.json": "results/v3/conformal.json", "surprise_threshold.json": "results/v3/surprise_threshold.json",
         "config.yaml": "config.yaml"}
COLS = ["tag", "variant", "seed", "condition", "disturb", "pair", "success", "cubes_correct", "sim_time_s", "plan_steps",
        "retries", "estops", "collisions", "surprises", "stalls", "observe_actions", "expert_available", "expert_chosen",
        "expert_overridden", "backend", "log_file"]


def freeze() -> dict:
    FROZEN.mkdir(parents=True, exist_ok=True)
    h = {}
    for dst, src in FILES.items():
        if Path(src).exists():
            shutil.copy(src, FROZEN / dst)
            h[dst] = file_hash(str(FROZEN / dst))
    sel = json.loads((OUT / "selected.json").read_text()) if (OUT / "selected.json").exists() else {}
    info = dict(files=h, selected=sel, git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "visor", "config.yaml"], text=True).strip()),
                frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "freeze.json").write_text(json.dumps(info, indent=1))
    return info


def check_frozen(info: dict) -> None:
    for dst, h in info["files"].items():
        if file_hash(str(FROZEN / dst)) != h or file_hash(FILES[dst]) != h:
            sys.exit(f"{FILES[dst]} differs from the frozen copy: refusing to run the test.")
    ch = subprocess.check_output(["git", "diff", "--name-only", info["git_commit"], "--", "visor/planning", "visor/models",
                                  "visor/perception", "visor/control", "visor/sim", "visor/hw", "visor/eval", "visor/data"],
                                 text=True).strip()
    if ch:
        sys.exit(f"Code changed after the freeze: {ch}")


def jobs_v3(run_id: str, alt: bool) -> list[dict]:
    J: list[dict] = []
    add = lambda **k: J.append(dict(dict(wm="default", run_id=run_id, episode_id=len(J)), **k))
    k = 0
    for cond, n in GEN:
        for _ in range(n):
            for m in ("full", "scripted"):
                add(seed=980000 + 100 * k, condition=cond, mode=m, tag="gen", variant=m)
            if alt:
                add(seed=980000 + 100 * k, condition=cond, mode="full", tag="gen", variant="alt_model", wm="alt")
            k += 1
    for i, cond in enumerate(ABL):
        for m in ("full", "random"):
            add(seed=983000 + 100 * i, condition=cond, mode=m, tag="ablation", variant=m, pair=i)
    for ti, t in enumerate(TYPES):
        for j in range(3):
            for m in ("full", "scripted", "random"):
                add(seed=985000 + 300 * ti + 100 * j, condition="standard", mode=m, tag="disturb", variant=m, disturb=t)
    for i in range(10):
        for m in ("full", "scripted"):
            add(seed=984000 + 100 * i, condition="standard", mode=m, tag="mock", variant=m, backend="mock", gaps_level=1.0)
    return J


V2_RUN = r"""
import json, sys
sys.path.insert(0, '.')
from visor.eval.run_eval import run_jobs
from visor.paths import load_config
if __name__ == '__main__':
    jobs, out, workers = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
    cfg = load_config('config.yaml')
    cfg['upgrades']['touch_ckpt'] = 'checkpoints/frozen/v2/touch.pt'
    r = run_jobs(jobs, cfg, dict(default='checkpoints/frozen/v2/visor_wm.pt'), workers)
    json.dump(r, open(out, 'w'), default=str)
"""


def run_v2(jobs: list[dict], workers: int) -> list[dict]:
    """Run jobs with v2's own code: a worktree of the ``v2`` branch, v2's frozen checkpoint and thresholds."""
    if not WT.exists():
        subprocess.run(["git", "worktree", "add", "--detach", str(WT), "v2"], check=True)
    if not (WT / "visor/data").exists():
        # v2's .gitignore hid this package from git. Its full mode uses only state_from_obs and constants from it, which
        # v3 left unchanged (checked by reproducing recorded v2 validation episodes, see DECISIONS.md)
        shutil.copytree("visor/data", WT / "visor/data", ignore=shutil.ignore_patterns("__pycache__"))
    (WT / "_run.py").write_text(V2_RUN)
    (WT / "_jobs.json").write_text(json.dumps(jobs))
    # a worker pool whose initialiser fails respawns for ever: import first, where an error is visible
    subprocess.run([str(Path(sys.executable).absolute()), "-c", "import sys; sys.path.insert(0, '.'); import visor.planning.mpc"],
                   cwd=WT, check=True)
    subprocess.run([str(Path(sys.executable).absolute()), "-W", "ignore", "_run.py", "_jobs.json", "_out.json", str(workers)],
                   cwd=WT, check=True, env=dict(os.environ, VISOR_QUIET="1", PYTHONPATH=str(WT.absolute())))
    return json.loads((WT / "_out.json").read_text())


def flat(r: dict) -> dict:
    e = r.get("expert") or {}
    return dict(r, expert_available=e.get("available", ""), expert_chosen=e.get("chosen", ""), expert_overridden=e.get("overridden", ""))


def table(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


def agg3(rows: list[dict]) -> dict:
    a = agg(rows)
    if a:
        a.pop("latency_mean_ms"), a.pop("latency_p95_ms")     # parallel run: planning latency is measured separately
        ok = [float(r["sim_time_s"]) for r in rows if r["success"]]
        a.update(mean_time_success_s=sum(ok) / len(ok) if ok else None,
                 collisions=sum(int(r.get("collisions") or 0) for r in rows),
                 expert_available=sum(int(r.get("expert_available") or 0) for r in rows),
                 expert_chosen=sum(int(r.get("expert_chosen") or 0) for r in rows),
                 expert_overridden=sum(int(r.get("expert_overridden") or 0) for r in rows))
    return a


def tables(res: list[dict], info: dict) -> dict:
    res = [flat(r) for r in res]
    T = {t: [r for r in res if r["tag"] == t] for t in ("gen", "ablation", "disturb", "mock")}
    table(T["gen"] + T["mock"], OUT / "eval_trials.csv")
    table(T["ablation"], OUT / "ablation.csv")
    table(T["disturb"], OUT / "disturbance.csv")
    V = [v for v in ("full", "scripted", "v2", "alt_model") if any(r["variant"] == v for r in T["gen"])]
    by = lambda rows, v: [r for r in rows if r["variant"] == v]
    moved = [r for r in T["gen"] if r["condition"] in ("base_relocation", "combined")]
    S = dict(freeze=info, generalization={v: agg3(by(T["gen"], v)) for v in V},
             per_condition={c: {v: agg3([r for r in by(T["gen"], v) if r["condition"] == c]) for v in V} for c, _ in GEN},
             paired_generalization={v: paired(T["gen"], "full", v) for v in V if v != "full"},
             ablation=dict(full=agg3(by(T["ablation"], "full")), random=agg3(by(T["ablation"], "random")),
                           paired=paired(T["ablation"], "full", "random")),
             disturbance=dict({t: {v: agg3([r for r in by(T["disturb"], v) if r["disturb"] == t]) for v in ("full", "scripted", "random")}
                               for t in TYPES},
                              all={v: agg3(by(T["disturb"], v)) for v in ("full", "scripted", "random")},
                              paired_full_vs_scripted=paired(T["disturb"], "full", "scripted"),
                              paired_full_vs_random=paired(T["disturb"], "full", "random")),
             no_recalibration={v: agg3(by(moved, v)) for v in V}, mock={v: agg3(by(T["mock"], v)) for v in ("full", "scripted")},
             paired_mock=paired(T["mock"], "full", "scripted"))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    plots(S, V)
    return S


def plots(S: dict, V: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = dict(full="VISOR v3", scripted="Scripted rules", v2="VISOR v2", alt_model="Other model type", random="No prediction")
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def bars(ax, d, vs, title, n):
        for i, v in enumerate(vs[::-1]):
            a = d[v]
            ax.barh(i, 100 * a["cube_accuracy"], color="#1f7ea6" if v == "full" else "#a7b1bd", height=0.62)
            ax.text(100 * a["cube_accuracy"] + 1, i, f"{a['cubes']}/{3 * a['n']} cubes, {a['success']}/{a['n']} scenes", va="center", fontsize=9)
        ax.set_yticks(range(len(vs)), [name[v] for v in vs[::-1]])
        ax.set_xlim(0, 135)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Cubes in the right bin, % ({n})")
    f, ax = plt.subplots(1, 2, figsize=(12, 3.2))
    bars(ax[0], S["generalization"], V, "Unseen scenes", "25 scenes")
    bars(ax[1], S["disturbance"]["all"], ["full", "scripted", "random"], "Scenes disturbed on purpose", "24 scenes")
    f.tight_layout()
    f.savefig(OUT / "plots" / "test_overview.png", dpi=150)
    f, ax = plt.subplots(figsize=(10, 3.6))
    for k, (v, c) in enumerate((("full", "#1f7ea6"), ("scripted", "#a7b1bd"), ("random", "#dde2e8"))):
        ax.bar([i + (k - 1) * 0.27 for i in range(len(TYPES))], [S["disturbance"][t][v]["cubes"] for t in TYPES], 0.25, color=c, label=name[v])
    ax.set_xticks(range(len(TYPES)), [t.replace("_", " ") for t in TYPES], fontsize=8)
    ax.set_yticks([0, 3, 6, 9])
    ax.set_ylabel("Cubes sorted of 9")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    f.tight_layout()
    f.savefig(OUT / "plots" / "test_disturbance.png", dpi=150)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--tables_only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="check the v2 worktree on two VALIDATION scenes")
    ap.add_argument("--rehearse", default=None, metavar="DIR", help="whole pipeline on a few VALIDATION scenes, results into DIR")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.smoke:
        J = [dict(wm="default", run_id="smoke_v2", episode_id=i, seed=850000 + 100 * i, condition="standard", mode="full", tag="gen",
                  variant="v2") for i in range(2)]
        print([(r["seed"], r["cubes_correct"], round(r["sim_time_s"], 1), r.get("error")) for r in run_v2(J, 2)])
        return
    if a.freeze:
        print(json.dumps(freeze(), indent=1))
        return
    if a.rehearse:
        OUT = Path(a.rehearse)
        OUT.mkdir(parents=True, exist_ok=True)
        J, n = [], {}
        for j in jobs_v3("rehearsal_v3", True):                 # two scenes per kind, 110000 below the test seeds
            s = n.setdefault((j["tag"], j.get("disturb")), [])
            if j["seed"] not in s and len(s) < 2:
                s.append(j["seed"])
            if j["seed"] in s:
                J.append(dict(j, seed=j["seed"] - 110000, episode_id=len(J)))
        assert all(870000 <= j["seed"] < 880000 for j in J)
        res = run_jobs(J, load_config("config.yaml"), dict(default=FILES["visor_wm.pt"], alt=FILES["alt_wm.pt"]), a.workers)
        v2j = [dict({k: j[k] for k in ("seed", "condition", "mode", "tag", "wm")}, run_id="rehearsal_v2", episode_id=i, variant="v2")
               for i, j in enumerate(x for x in J if x["tag"] == "gen" and x["variant"] == "full")]
        S = tables(res + run_v2(v2j, 2), {})
        print({k: {v: (x["success"], x["n"]) for v, x in S[k].items()} for k in ("generalization", "mock")}, [r["error"] for r in res if r.get("error")])
        return
    info = json.loads((OUT / "freeze.json").read_text())
    raw = OUT / "eval_raw.json"
    if a.tables_only:
        d = json.loads(raw.read_text())
        tables(d["results"], d["freeze"])
        return
    if not a.run:
        ap.error("--freeze, --run or --tables_only")
    if raw.exists():
        sys.exit(f"{raw} exists: the test set is used exactly once.")
    check_frozen(info)
    os.environ["VISOR_QUIET"] = "1"
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_test_v3"
    ck = dict(default=str(FROZEN / "visor_wm.pt"))
    alt = (FROZEN / "alt_wm.pt").exists()
    if alt:
        ck["alt"] = str(FROZEN / "alt_wm.pt")
    J = jobs_v3(run_id, alt)
    res = run_jobs(J, load_config(str(FROZEN / "config.yaml")), ck, a.workers)
    raw.write_text(json.dumps(dict(run_id=run_id, freeze=info, results=res), indent=1, default=str))
    v2j = [dict({k: j[k] for k in ("seed", "condition", "mode", "tag", "wm")}, run_id=run_id + "_v2", episode_id=i, variant="v2")
           for i, j in enumerate(x for x in J if x["tag"] == "gen" and x["variant"] == "full")]
    res += run_v2(v2j, min(4, a.workers))
    raw.write_text(json.dumps(dict(run_id=run_id, freeze=info, results=res), indent=1, default=str))
    S = tables(res, info)
    print(json.dumps({k: S[k] for k in ("generalization", "paired_generalization", "ablation", "mock", "no_recalibration")}, indent=1, default=float))
    print(json.dumps(S["disturbance"]["all"], indent=1, default=float))


if __name__ == "__main__":
    main()
