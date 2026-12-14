"""v2 validation runs (tuning only: validation seeds, never test seeds).

    python scripts/validate.py                                   # 14 standard validation scenes, full mode, sim
    python scripts/validate.py --modes full scripted random      # + baselines on the same seeds
    python scripts/validate.py --backend mock                    # Mock hardware with randomized hidden gaps
    python scripts/validate.py --ckpt checkpoints/v2/round2.pt --tag r2

Seeds: 850000 + 100 k (the 14 v1 validation scenes: 4 standard + 2 x layout/lighting/surface/base_relocation/combined).
Writes results/v2/val_<tag>_<backend>.json and appends one line per mode to results/v2/validation_log.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]


def val_jobs(modes, run_id, backend, gaps_level, n_std=4, base_seed=850000):
    jobs, k = [], 0
    for c in CONDS:
        for _ in range(n_std if c == "standard" else max(1, n_std // 2)):
            seed = base_seed + 100 * k
            for m in modes:
                jobs.append(dict(seed=seed, condition=c, mode=m, wm="default", run_id=run_id, episode_id=len(jobs),
                                 tag="val", backend=backend, gaps_level=gaps_level))
            k += 1
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--modes", nargs="+", default=["full"])
    ap.add_argument("--backend", default="sim", choices=["sim", "mock"])
    ap.add_argument("--gaps_level", type=float, default=1.0)
    ap.add_argument("--tag", default="r0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[], metavar="UPGRADE=0|1",
                    help="override config `upgrades:` switches for an on/off comparison, e.g. --set touch=0 stall=1")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg.setdefault("upgrades", {})[k] = bool(int(v)) if v in ("0", "1") else v
    P = paths(cfg)
    ckpt = a.ckpt or str(P["checkpoints"] / "default.pt")
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_val_{a.tag}_{a.backend}"
    jobs = val_jobs(a.modes, run_id, a.backend, a.gaps_level)
    res = run_jobs(jobs, cfg, {"default": ckpt}, a.workers)
    P["results"].mkdir(parents=True, exist_ok=True)
    out = P["results"] / f"val_{a.tag}_{a.backend}.json"
    json.dump(dict(run_id=run_id, ckpt=ckpt, upgrades=cfg.get("upgrades", {}), ckpt_sha=file_hash(ckpt), results=res), open(out, "w"), indent=1, default=str)
    log = P["results"] / "validation_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "backend", "mode", "ckpt_sha", "n", "success", "cubes", "mean_time_s", "retries", "estops",
                        "stalls", "surprises", "upgrades"])
        for m in a.modes:
            rs = [r for r in res if r["mode"] == m]
            row = [time.strftime("%Y-%m-%d %H:%M"), a.tag, a.backend, m, file_hash(ckpt), len(rs),
                   sum(bool(r["success"]) for r in rs), sum(int(r["cubes_correct"]) for r in rs),
                   round(sum(float(r["sim_time_s"]) for r in rs) / max(1, len(rs)), 1),
                   sum(int(r.get("retries", 0)) for r in rs), sum(int(r.get("estops", 0)) for r in rs),
                   sum(int(r.get("stalls", 0)) for r in rs), sum(int(r.get("surprises", 0)) for r in rs),
                   " ".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in cfg.get("upgrades", {}).items()
                            if isinstance(v, bool))]
            w.writerow(row)
            print(f"VALIDATION [{a.tag} {a.backend} {m}]: success {row[6]}/{row[5]}, cubes {row[7]}/{3 * row[5]}, "
                  f"mean time {row[8]} s, retries {row[9]}, e-stops {row[10]}, stalls {row[11]}, surprises {row[12]}")


if __name__ == "__main__":
    main()
