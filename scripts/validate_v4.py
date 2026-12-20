"""v4 validation in both camera modes (model / feature selection only; never test seeds).

    python scripts/validate_v4.py --tag NAME [--camera-mode overhead_wrist] [--sets val60 std14 dist wrist mock]
                                  [--modes full scripted] [--pack auto|working|v3|FOLDER] [--ckpt PATH] [--set a.b=1 ...]

Sets: val60 = 990000+ (60), std14 = 850000+ (14), dist = 960000+ (8 types x 3), wrist = 965000+ (wrist-critical: rim,
wrong bin, touching, near-edge, occlusion, misaligned arm; 5 each), mock = 965000+ (10 Mock-hardware episodes).
Writes results/v4/val/<tag>.json and one line per (set, mode) to results/v4/val/log.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_v3 import CONDS, agg, jobs_for as jobs_v3, override  # noqa: E402
from visor.cameras import mode_of  # noqa: E402
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, find_pack  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.sim.disturb import TYPES, WRIST_TYPES  # noqa: E402

OUT = Path("results/v4/val")


def jobs_for(name: str) -> list[dict]:
    if name == "wrist":
        return [dict(seed=965000 + 100 * ti + 10 * k, condition="standard", disturb=t) for ti, t in enumerate(WRIST_TYPES) for k in range(5)]
    if name == "wrist2":                         # five more scenes per type and three more per disturbance: less noise
        return [dict(seed=965000 + 100 * ti + 10 * k, condition="standard", disturb=t) for ti, t in enumerate(WRIST_TYPES) for k in range(5, 10)]
    if name == "dist2":
        return [dict(seed=960000 + 1000 * ti + 100 * k, condition="standard", disturb=t) for ti, t in enumerate(TYPES) for k in range(3, 6)]
    return jobs_v3(name)


def resolve(cfg: dict, pack: str, ckpt: str | None):
    """(configs, checkpoints) for run_jobs: the active mode's model set and, for overhead_wrist, its fallback."""
    mode = mode_of(cfg)
    cfgs, ck = {}, {}
    try:
        p = find_pack(cfg, mode, pack)
        cfgs["default"], ck["default"] = p.config(cfg), ckpt or p.wm
    except Exception as e:                       # during development: any checkpoint with v3's side models
        if not ckpt:
            raise
        print(f"[validate] no model set ({e}); using {ckpt} alone")
        cfgs["default"], ck["default"] = cfg, ckpt
    if mode == "overhead_wrist":
        try:
            f = find_pack(cfg, "overhead_only", "auto" if pack not in ("working", "frozen") else pack)
            cfgs["fallback"], ck["fallback"] = f.config(cfg), f.wm
        except Exception:
            pass
    return cfgs, ck


def validate(tag: str, sets, modes, cfg: dict, pack: str = "auto", ckpt: str | None = None, workers: int = 10, extra=None, kvs=()) -> dict:
    os.environ.setdefault("VISOR_QUIET", "1")
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_v4val_{tag}"
    cfgs, ck = resolve(cfg, pack, ckpt)
    for c in cfgs.values():
        override(c, list(kvs))                   # command-line overrides win over the pack's own settings
    jobs = [dict(j, mode=m, wm="default", run_id=run_id, tag=st, set=st) for st in sets for m in modes for j in jobs_for(st)]
    for k, j in enumerate(jobs):
        j["episode_id"] = k
    t0 = time.time()
    res = run_jobs(jobs, cfgs["default"], ck, workers, cfgs)
    S = {st: {m: agg([r for r in res if r["set"] == st and r["mode"] == m]) for m in modes} for st in sets}
    sub = lambda key, names, st: {m: {c: agg([r for r in res if r["mode"] == m and r["set"] == st and r.get(key) == c]) for c in names} for m in modes}
    per = sub("condition", CONDS, "val60") if "val60" in sets else {}
    dist = sub("disturb", TYPES, "dist") if "dist" in sets else {}
    wr = sub("disturb", WRIST_TYPES, "wrist") if "wrist" in sets else {}
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(tag=tag, run_id=run_id, camera_mode=mode_of(cfgs["default"]), ckpt=ck["default"], ckpt_sha=file_hash(ck["default"]), seconds=time.time() - t0,
               upgrades=cfgs["default"].get("upgrades"), planner=cfgs["default"].get("planner"), wrist=cfgs["default"].get("wrist"), summary=S,
               per_condition=per, per_disturbance=dist, per_wrist=wr, results=res, **(extra or {}))
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    log = OUT / "log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "camera_mode", "set", "mode", "ckpt", "n", "success", "cubes", "time_s", "contact_steps", "stalls", "retries"])
        for st in sets:
            for m in modes:
                a = S[st][m]
                w.writerow([time.strftime("%F %T"), tag, out["camera_mode"], st, m, out["ckpt_sha"], a["n"], a["success"], a["cubes"], a["time_s"],
                            a["collisions"], a["stalls"], a["retries"]])
                print(f"[{tag}] {out['camera_mode']} {st:6s} {m:9s} full {a['success']}/{a['n']}  cubes {a['cubes']}/{3 * a['n']}  "
                      f"{a['time_s']} s  contact {a['collisions']} stalls {a['stalls']} retries {a['retries']} estop {a['estops']}", flush=True)
    for D in (per, dist, wr):
        for m in D:
            print(f"   {m}: " + "  ".join(f"{c} {v['success']}/{v['n']}" for c, v in D[m].items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    add_mode_arg(ap)
    ap.add_argument("--sets", nargs="+", default=["val60", "std14", "dist", "wrist"])
    ap.add_argument("--modes", nargs="+", default=["full"])
    ap.add_argument("--pack", default="working")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = apply_mode(load_config(), a.camera_mode)
    validate(a.tag, a.sets, a.modes, cfg, a.pack, a.ckpt, a.workers, extra=dict(overrides=a.set), kvs=a.set)


if __name__ == "__main__":
    main()
