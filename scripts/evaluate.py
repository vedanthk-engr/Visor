"""Frozen evaluation: 25 generalization trials + 10 paired ablation scenes (+ extra baselines).

python scripts/evaluate.py [--quick] [--val]   (--val: tuning run on VALIDATION seeds, never the test seeds)
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import yaml

from visor.eval.run_eval import run_jobs
from visor.models.ensemble import file_hash

ABL_CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined",
             "standard", "layout", "lighting", "combined"]


def freeze() -> dict:
    Path("checkpoints/frozen").mkdir(parents=True, exist_ok=True)
    shutil.copy("checkpoints/default.pt", "checkpoints/frozen/visor_wm.pt")
    alt = json.load(open("results/world_model_eval.json"))
    other = [k for k in alt["test"] if k != alt["chosen"]]
    for k in other:
        shutil.copy(f"checkpoints/{k}.pt", f"checkpoints/frozen/{k}.pt")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    info = dict(checkpoint="checkpoints/frozen/visor_wm.pt", sha256_16=file_hash("checkpoints/frozen/visor_wm.pt"),
                model=alt["chosen"], git_commit=commit, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                alt_models={k: f"checkpoints/frozen/{k}.pt" for k in other},
                note="No gradient updates or new demonstrations after this point.")
    json.dump(info, open("results/freeze.json", "w"), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true", help="tuning run on validation seeds")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--skip_extras", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config.yaml"))
    run_id = time.strftime("%Y%m%d_%H%M%S") + ("_val" if a.val else "_test")
    if a.val:
        ckpts = {"default": "checkpoints/default.pt"}
        base_seed = 850000
        n = 2 if a.quick else 4
        jobs = []
        for c in ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]:
            for k in range(n if c == "standard" else max(1, n // 2)):
                jobs.append(dict(seed=base_seed + 100 * len(jobs), condition=c, mode="full", wm="default",
                                 run_id=run_id, episode_id=len(jobs), tag="val"))
        res = run_jobs(jobs, cfg, ckpts, a.workers)
        ok = sum(r["success"] for r in res)
        print(f"VALIDATION: full-task success {ok}/{len(res)}; cubes {sum(r['cubes_correct'] for r in res)}/{3 * len(res)}")
        json.dump(res, open(f"results/val_run_{run_id}.json", "w"), indent=1, default=str)
        return

    info = freeze()
    print("frozen:", info)
    ckpts = {"default": "checkpoints/frozen/visor_wm.pt", **{k: v for k, v in info["alt_models"].items()}}
    off = cfg["eval"]["test_seed_offset"]
    jobs = []
    # 25 generalization trials (fresh seeds, never used for training/validation)
    for c, n in cfg["eval"]["generalization"].items():
        for k in range(n):
            jobs.append(dict(seed=off + 1000 * list(cfg["eval"]["generalization"]).index(c) + k, condition=c,
                             mode="full", wm="default", run_id=run_id, episode_id=len(jobs), tag="generalization"))
    # 10 paired ablation scenes: full vs prediction-disabled (random candidate), same seed & budget & generator
    for k, c in enumerate(ABL_CONDS[: cfg["eval"]["ablation_scenes"]]):
        seed = off + 50000 + k
        for mode in ("full", "random"):
            jobs.append(dict(seed=seed, condition=c, mode=mode, wm="default", run_id=run_id,
                             episode_id=len(jobs), tag=f"ablation", pair=k))
        if not a.skip_extras:
            jobs.append(dict(seed=seed, condition=c, mode="scripted", run_id=run_id, episode_id=len(jobs),
                             tag="extra_scripted", pair=k))
            for alt in info["alt_models"]:
                jobs.append(dict(seed=seed, condition=c, mode="full", wm=alt, run_id=run_id, episode_id=len(jobs),
                                 tag=f"extra_{alt}", pair=k))
    if not a.skip_extras:
        # calibration ablation: base-relocated scenes WITHOUT wiggle calibration (assume nominal base)
        for k in range(5):
            jobs.append(dict(seed=off + 60000 + k, condition="base_relocation", mode="full", wm="default",
                             run_id=run_id, episode_id=len(jobs), tag="extra_nominal_base", nominal_base=True, pair=k))
            jobs.append(dict(seed=off + 60000 + k, condition="base_relocation", mode="full", wm="default",
                             run_id=run_id, episode_id=len(jobs), tag="extra_calibrated_base", pair=k))
    if a.quick:
        jobs = jobs[:8]
    res = run_jobs(jobs, cfg, ckpts, a.workers)
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(run_id=run_id, freeze=info, results=res), open("results/eval_raw.json", "w"), indent=1, default=str)
    write_tables(res, info, run_id, cfg)


def write_tables(res, info, run_id, cfg):
    cols = ["episode_id", "tag", "condition", "seed", "mode", "wm", "success", "cubes_correct", "sim_time_s", "plan_steps",
            "retries", "estops", "collisions", "surprises", "observe_actions", "latency_mean_ms", "latency_p95_ms",
            "calib_trans_err_mm", "calib_yaw_err_deg", "log_file"]

    def row(r):
        d = {c: r.get(c, "") for c in cols}
        d["calib_trans_err_mm"] = r.get("calib", {}).get("trans_err_mm", "")
        d["calib_yaw_err_deg"] = r.get("calib", {}).get("yaw_err_deg", "")
        return d

    gen = [r for r in res if r["tag"] == "generalization"]
    with open("results/eval_trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in gen:
            w.writerow(row(r))
    abl = [r for r in res if r["tag"] != "generalization"]
    with open("results/ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols + ["pair"])
        w.writeheader()
        for r in abl:
            d = row(r)
            d["pair"] = r.get("pair", "")
            w.writerow(d)
    summ = dict(run_id=run_id, checkpoint=info, generalization={}, ablation={}, extras={})
    for c in cfg["eval"]["generalization"]:
        rs = [r for r in gen if r["condition"] == c]
        if not rs:
            continue
        lat = [r["latency_mean_ms"] for r in rs]
        summ["generalization"][c] = dict(
            n=len(rs), full_task_success=float(np.mean([r["success"] for r in rs])),
            cube_accuracy=float(np.mean([r["cubes_correct"] / 3 for r in rs])),
            completion_time_s=float(np.mean([r["sim_time_s"] for r in rs])),
            retries=float(np.mean([r["retries"] for r in rs])), estops=float(np.mean([r["estops"] for r in rs])),
            surprises=float(np.mean([r["surprises"] for r in rs])),
            latency_mean_ms=float(np.mean(lat)), latency_p95_ms=float(np.mean([r["latency_p95_ms"] for r in rs])))
    changed = [v["full_task_success"] for k, v in summ["generalization"].items() if k != "standard"]
    summ["standard_success"] = summ["generalization"].get("standard", {}).get("full_task_success")
    summ["changed_conditions_mean_success"] = float(np.mean(changed)) if changed else None
    summ["overall_success"] = float(np.mean([r["success"] for r in gen])) if gen else None
    for tag in sorted(set(r["tag"] for r in abl)):
        for mode in sorted(set(r["mode"] for r in abl if r["tag"] == tag)):
            rs = [r for r in abl if r["tag"] == tag and r["mode"] == mode]
            key = f"{tag}:{mode}"
            d = dict(n=len(rs), full_task_success=float(np.mean([r["success"] for r in rs])),
                     cube_accuracy=float(np.mean([r["cubes_correct"] / 3 for r in rs])),
                     completion_time_s=float(np.mean([r["sim_time_s"] for r in rs])),
                     collisions=float(np.mean([r["collisions"] for r in rs])),
                     latency_mean_ms=float(np.mean([r["latency_mean_ms"] for r in rs])))
            if tag.startswith("extra_") and "base" in tag:
                d["calib_trans_err_mm"] = [r.get("calib", {}).get("trans_err_mm") for r in rs]
            (summ["ablation"] if tag == "ablation" else summ["extras"])[key] = d
    json.dump(summ, open("results/summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "checkpoint"}, indent=1, default=str))


if __name__ == "__main__":
    main()
