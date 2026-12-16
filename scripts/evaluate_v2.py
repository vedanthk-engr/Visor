"""Stage 14 — freeze and evaluate V.I.S.O.R. v2 (TEST seeds; run exactly once, after the freeze).

    python scripts/evaluate_v2.py --freeze          # copy checkpoints + record hashes (no evaluation)
    python scripts/evaluate_v2.py --run             # the one test evaluation (refuses if results already exist)

Test sets (never used before this point):
  generalization  950000 + 100 k : 25 scenes (5 std, 5 layout, 5 lighting, 5 surface, 3 base relocation, 2 combined)
                  modes: full (frozen config), prediction-disabled ("random": same generator, budget, perception and
                  active-perception rule), scripted controller, flat-MLP world model, "v1 method" (v1's planner = the
                  same architecture with every v2 upgrade off);
  ablation        955000 + 100 k : 10 paired scenes, full vs prediction-disabled;
  disturbance     970000 + 1000 t + 100 k : 3 scenes x 8 disturbance types, full vs scripted vs prediction-disabled;
  mock            975000 + 100 k : 10 episodes through the hardware code path on Mock with randomized gaps;
  no-recalibration: the base-relocation and combined generalization scenes (base moved, wiggle calibration only),
                  reported separately.
The v1 checkpoint itself runs on the SO-ARM100 twin, a different arm, so it is not comparable on these scenes (its
v1 numbers stay in results/v1/).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.sim.disturb import TYPES  # noqa: E402

FROZEN = Path("checkpoints/frozen/v2")
OUT = Path("results/v2")
GEN = [("standard", 5), ("layout", 5), ("lighting", 5), ("surface", 5), ("base_relocation", 3), ("combined", 2)]
ABL = ["standard", "layout", "lighting", "surface", "base_relocation", "combined", "standard", "layout", "lighting",
       "combined"]
OFF = dict(touch=False, stall=False, conformal=False, value=False, ik_table=False)


def freeze(cfg: dict) -> dict:
    FROZEN.mkdir(parents=True, exist_ok=True)
    files = {"visor_wm.pt": "checkpoints/v2/default.pt", "flat_mlp.pt": "checkpoints/v2/flat_mlp.pt",
             "touch.pt": "checkpoints/v2/touch.pt", "value.pt": "checkpoints/v2/value.pt",
             "ik_table_so101.npz": "checkpoints/v2/ik_table_so101.npz"}
    out = {}
    for dst, src in files.items():
        if Path(src).exists():
            shutil.copy(src, FROZEN / dst)
            out[dst] = file_hash(str(FROZEN / dst))
    for f in ("surprise_threshold.json", "conformal.json"):
        shutil.copy(OUT / f, FROZEN / f)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    info = dict(files=out, git_commit=commit, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                upgrades=cfg.get("upgrades", {}), planner=cfg["planner"],
                note="flat_mlp.pt is the flat-MLP ensemble from the round-1 training run (expert + on-policy data); "
                     "the chosen object-centric model is round 0. No training or tuning after this point.")
    (OUT / "freeze.json").write_text(json.dumps(info, indent=1))
    return info


def jobs_all(run_id: str) -> list[dict]:
    jobs = []

    def add(**kw):
        kw.setdefault("wm", "default")
        jobs.append(dict(run_id=run_id, episode_id=len(jobs), **kw))
    k = 0
    for cond, n in GEN:
        for _ in range(n):
            seed = 950000 + 100 * k
            for m in ("full", "random", "scripted"):
                add(seed=seed, condition=cond, mode=m, tag="gen", variant=m)
            add(seed=seed, condition=cond, mode="full", tag="gen", variant="flat_mlp", wm="flat")
            add(seed=seed, condition=cond, mode="full", tag="gen", variant="v1_method", upgrades=OFF)
            k += 1
    for i, cond in enumerate(ABL):
        for m in ("full", "random"):
            add(seed=955000 + 100 * i, condition=cond, mode=m, tag="ablation", variant=m, pair=i)
    for ti, t in enumerate(TYPES):
        for k in range(3):
            for m in ("full", "scripted", "random"):
                add(seed=970000 + 1000 * ti + 100 * k, condition="standard", mode=m, tag="disturb", variant=m,
                    disturb=t)
    for i in range(10):
        add(seed=975000 + 100 * i, condition="standard", mode="full", tag="mock", variant="full", backend="mock",
            gaps_level=1.0)
    return jobs


def boot_ci(diff: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    if len(diff) == 0:
        return [float("nan")] * 2
    m = [rng.choice(diff, len(diff)).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sign_test(diff: np.ndarray) -> float:
    """Two-sided exact sign test p-value (ties dropped)."""
    from math import comb
    pos, neg = int((diff > 0).sum()), int((diff < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def agg(rows: list[dict]) -> dict:
    if not rows:
        return {}
    n = len(rows)
    lat = [float(r["latency_mean_ms"]) for r in rows if r.get("latency_mean_ms")]
    p95 = [float(r["latency_p95_ms"]) for r in rows if r.get("latency_p95_ms")]
    return dict(n=n, success=sum(bool(r["success"]) for r in rows), cubes=sum(int(r["cubes_correct"]) for r in rows),
                cube_accuracy=sum(int(r["cubes_correct"]) for r in rows) / (3 * n),
                mean_time_s=float(np.mean([float(r["sim_time_s"]) for r in rows])),
                retries=sum(int(r.get("retries", 0)) for r in rows), estops=sum(int(r.get("estops", 0)) for r in rows),
                surprises=sum(int(r.get("surprises", 0)) for r in rows), stalls=sum(int(r.get("stalls", 0)) for r in rows),
                latency_mean_ms=float(np.mean(lat)) if lat else None, latency_p95_ms=float(np.mean(p95)) if p95 else None)


def paired(rows, a: str, b: str, key="variant") -> dict:
    A = {(r["seed"], r.get("disturb")): r for r in rows if r[key] == a}
    B = {(r["seed"], r.get("disturb")): r for r in rows if r[key] == b}
    ks = sorted(set(A) & set(B), key=str)
    d = np.array([int(A[k]["cubes_correct"]) - int(B[k]["cubes_correct"]) for k in ks], float)
    ds = np.array([int(bool(A[k]["success"])) - int(bool(B[k]["success"])) for k in ks], float)
    return dict(n_pairs=len(ks), cubes_diff_mean=float(d.mean()) if len(d) else None, cubes_diff_ci95=boot_ci(d),
                sign_test_p_cubes=sign_test(d), success_diff=int(ds.sum()), sign_test_p_success=sign_test(ds))


def tables(res: list[dict], info: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["tag", "variant", "seed", "condition", "disturb", "pair", "success", "cubes_correct", "sim_time_s",
            "retries", "estops", "collisions", "surprises", "stalls", "observe_actions", "latency_mean_ms",
            "latency_p95_ms", "backend", "log_file"]

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
    gen = [r for r in res if r["tag"] == "gen"]
    abl = [r for r in res if r["tag"] == "ablation"]
    dis = [r for r in res if r["tag"] == "disturb"]
    mock = [r for r in res if r["tag"] == "mock"]
    write(OUT / "eval_trials.csv", gen + mock)
    write(OUT / "ablation.csv", abl)
    write(OUT / "disturbance.csv", dis)
    S = dict(freeze=info, generalization={}, per_condition={}, ablation={}, disturbance={}, mock=agg(mock),
             no_recalibration={})
    for v in ("full", "random", "scripted", "flat_mlp", "v1_method"):
        S["generalization"][v] = agg([r for r in gen if r["variant"] == v])
        S["no_recalibration"][v] = agg([r for r in gen if r["variant"] == v
                                        and r["condition"] in ("base_relocation", "combined")])
    for c, _ in GEN:
        S["per_condition"][c] = {v: agg([r for r in gen if r["variant"] == v and r["condition"] == c])
                                 for v in ("full", "random", "scripted", "flat_mlp", "v1_method")}
    S["paired_generalization"] = {b: paired(gen, "full", b) for b in ("random", "scripted", "flat_mlp", "v1_method")}
    S["ablation"] = dict(full=agg([r for r in abl if r["variant"] == "full"]),
                         random=agg([r for r in abl if r["variant"] == "random"]),
                         paired=paired(abl, "full", "random"))
    for t in TYPES:
        S["disturbance"][t] = {v: agg([r for r in dis if r["disturb"] == t and r["variant"] == v])
                               for v in ("full", "scripted", "random")}
    S["disturbance"]["all"] = {v: agg([r for r in dis if r["variant"] == v]) for v in ("full", "scripted", "random")}
    S["disturbance"]["paired_full_vs_scripted"] = paired(dis, "full", "scripted")
    S["disturbance"]["paired_full_vs_random"] = paired(dis, "full", "random")
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    plots(S)
    return S


def plots(S: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    names = ["full", "v1_method", "flat_mlp", "scripted", "random"]
    labels = ["VISOR v2", "v1 method", "flat-MLP WM", "scripted", "no prediction"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    g = S["generalization"]
    ax[0].bar(labels, [100 * g[n]["cube_accuracy"] for n in names], color=["#2a6fdb"] + ["#9aa5b1"] * 4)
    ax[0].set_ylabel("cubes sorted correctly (%)")
    ax[0].set_title("Sim test, 25 scenes (seeds 950000+)")
    d = S["disturbance"]["all"]
    dn = ["full", "scripted", "random"]
    ax[1].bar(["VISOR v2", "scripted", "no prediction"], [100 * d[n]["cube_accuracy"] for n in dn],
              color=["#2a6fdb", "#9aa5b1", "#9aa5b1"])
    ax[1].set_title("Disturbance test, 24 scenes (seeds 970000+)")
    for a in ax:
        a.set_ylim(0, 100)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "test_overview.png", dpi=150)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    types = [t for t in TYPES]
    w = 0.27
    for k, (v, col) in enumerate((("full", "#2a6fdb"), ("scripted", "#9aa5b1"), ("random", "#d6dbe0"))):
        ax.bar(np.arange(len(types)) + (k - 1) * w, [100 * S["disturbance"][t][v]["cube_accuracy"] for t in types],
               w, label={"full": "VISOR v2", "scripted": "scripted", "random": "no prediction"}[v], color=col)
    ax.set_xticks(range(len(types)), [t.replace("_", " ") for t in types], fontsize=8)
    ax.set_ylabel("cubes sorted (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "test_disturbance.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--tables_only", action="store_true", help="rebuild tables from results/v2/eval_raw.json")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config("config_v2.yaml")
    if a.freeze:
        print(json.dumps(freeze(cfg), indent=1))
        return
    if a.tables_only:
        raw = json.loads((OUT / "eval_raw.json").read_text())
        tables(raw["results"], raw["freeze"])
        return
    if not a.run:
        ap.error("--freeze, --run or --tables_only")
    if (OUT / "eval_raw.json").exists():
        sys.exit("results/v2/eval_raw.json exists: the test set is used exactly once.")
    info = json.loads((OUT / "freeze.json").read_text())
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_test_v2"
    ckpts = {"default": str(FROZEN / "visor_wm.pt"), "flat": str(FROZEN / "flat_mlp.pt")}
    res = run_jobs(jobs_all(run_id), cfg, ckpts, a.workers)
    (OUT / "eval_raw.json").write_text(json.dumps(dict(run_id=run_id, freeze=info, results=res), indent=1, default=str))
    S = tables(res, info)
    print(json.dumps({k: S[k] for k in ("generalization", "ablation", "mock")}, indent=1, default=float))


if __name__ == "__main__":
    main()
