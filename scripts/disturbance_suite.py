"""Stage 8: disturbance robustness suite on validation seeds 960000+ (never test seeds).

Three modes on identical seeds and budgets: full system, scripted rule-based controller (same perception),
prediction-disabled baseline (random candidate from the same generator). Writes results/v2/disturbance_val.csv
(one row per disturbance type x mode) and results/v2/disturbance_val.json (every episode).

    python scripts/disturbance_suite.py --seeds 3 --workers 4 [--set stall=0]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402
from visor.sim.disturb import TYPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--modes", nargs="+", default=["full", "scripted", "random"])
    ap.add_argument("--types", nargs="+", default=list(TYPES))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg.setdefault("upgrades", {})[k] = bool(int(v)) if v in ("0", "1") else v
    P = paths(cfg)
    ckpt = a.ckpt or str(P["checkpoints"] / "default.pt")
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_disturb" + (f"_{a.tag}" if a.tag else "")
    jobs = []
    for ti, t in enumerate(TYPES):
        if t not in a.types:
            continue
        for k in range(a.seeds):
            seed = 960000 + 1000 * ti + 100 * k
            for m in a.modes:
                jobs.append(dict(seed=seed, condition="standard", mode=m, wm="default", run_id=run_id,
                                 episode_id=len(jobs), tag="disturb", disturb=t))
    res = run_jobs(jobs, cfg, {"default": ckpt}, a.workers)
    suffix = f"_{a.tag}" if a.tag else ""
    json.dump(dict(run_id=run_id, ckpt=ckpt, upgrades=cfg.get("upgrades", {}), results=res),
              open(P["results"] / f"disturbance_val{suffix}.json", "w"), indent=1, default=str)
    with open(P["results"] / f"disturbance_val{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["disturbance", "mode", "n", "applied", "success", "cubes", "mean_time_s", "retries", "surprises",
                    "stalls", "estops"])
        for t in a.types:
            for m in a.modes:
                rs = [r for r in res if r.get("disturb") == t and r["mode"] == m]
                if not rs:
                    continue
                row = [t, m, len(rs), sum(bool((r.get("disturbance") or {}).get("applied")) for r in rs),
                       sum(bool(r["success"]) for r in rs), sum(int(r["cubes_correct"]) for r in rs),
                       round(sum(float(r["sim_time_s"]) for r in rs) / len(rs), 1),
                       sum(int(r.get("retries", 0)) for r in rs), sum(int(r.get("surprises", 0)) for r in rs),
                       sum(int(r.get("stalls", 0)) for r in rs), sum(int(r.get("estops", 0)) for r in rs)]
                w.writerow(row)
                print(" ".join(map(str, row)), flush=True)


if __name__ == "__main__":
    main()
