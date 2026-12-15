"""v3 validation (model / upgrade selection only; never test seeds).

    python scripts/validate_v3.py --tag NAME [--sets val60 std14 dist mock] [--modes full scripted random]
                                  [--ckpt PATH] [--set upgrades.expert_proposals=1 planner.cem_iters=1 ...]

Sets: std14 = 850000+ (the 14 v1/v2 scenes), val60 = 990000+ (60 scenes, 10 per condition), dist = 960000+ (8
disturbance types x 3 scenes), mock = 965000+ (10 Mock-hardware episodes).
Writes results/v3/val/<tag>.json and one line per (set, mode) to results/v3/val/log.csv.
Latency from these parallel runs is NOT reported as planning latency (see scripts/profile_decision.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.eval.run_eval import run_jobs  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402
from visor.sim.disturb import TYPES  # noqa: E402

CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
OUT = Path("results/v3/val")


def jobs_for(name: str) -> list[dict]:
    if name == "std14":
        out, k = [], 0
        for c in CONDS:
            for _ in range(4 if c == "standard" else 2):
                out.append(dict(seed=850000 + 100 * k, condition=c))
                k += 1
        return out
    if name == "val60":
        return [dict(seed=990000 + 1000 * ci + 10 * k, condition=c) for ci, c in enumerate(CONDS) for k in range(10)]
    if name == "dist":
        return [dict(seed=960000 + 1000 * ti + 100 * k, condition="standard", disturb=t)
                for ti, t in enumerate(TYPES) for k in range(3)]
    if name == "mock":
        return [dict(seed=965000 + 100 * k, condition="standard", backend="mock", gaps_level=1.0) for k in range(10)]
    raise ValueError(name)


def override(cfg: dict, kvs: list[str]) -> dict:
    for kv in kvs:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except Exception:
            pass
        d = cfg
        ks = k.split(".")
        for q in ks[:-1]:
            d = d.setdefault(q, {})
        d[ks[-1]] = bool(v) if isinstance(d.get(ks[-1]), bool) else v
    return cfg


def agg(rs: list[dict]) -> dict:
    n = max(1, len(rs))
    s = lambda k: sum(float(r.get(k, 0) or 0) for r in rs)
    ex = defaultdict(int)
    for r in rs:
        for k, v in (r.get("expert") or {}).items():
            ex[k] += v
    return dict(n=len(rs), success=sum(bool(r["success"]) for r in rs), cubes=int(s("cubes_correct")),
                time_s=round(s("sim_time_s") / n, 1), retries=int(s("retries")), estops=int(s("estops")),
                collisions=int(s("collisions")), stalls=int(s("stalls")), surprises=int(s("surprises")),
                pipe_used=sum((r.get("pipeline") or {}).get("used", 0) for r in rs),
                pipe_discarded=sum((r.get("pipeline") or {}).get("discarded", 0) for r in rs), expert=dict(ex))


def validate(tag: str, sets, modes, cfg: dict, ckpt: str, workers: int = 10, quiet: bool = False, extra=None) -> dict:
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_v3val_{tag}"
    jobs = [dict(j, mode=m, wm="default", run_id=run_id, tag=st, set=st)
            for st in sets for m in modes for j in jobs_for(st)]
    for k, j in enumerate(jobs):
        j["episode_id"] = k
    # long episodes first would need history; interleave sets so the pool stays busy
    res = run_jobs(jobs, cfg, {"default": ckpt}, workers)
    S = {st: {m: agg([r for r in res if r["set"] == st and r["mode"] == m]) for m in modes} for st in sets}
    per = {m: {c: agg([r for r in res if r["mode"] == m and r["set"] == "val60" and r["condition"] == c])
               for c in CONDS} for m in modes} if "val60" in sets else {}
    dist = {m: {t: agg([r for r in res if r["mode"] == m and r.get("disturb") == t]) for t in TYPES}
            for m in modes} if "dist" in sets else {}
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(tag=tag, run_id=run_id, ckpt=ckpt, ckpt_sha=file_hash(ckpt), upgrades=cfg.get("upgrades"),
               planner=cfg.get("planner"), summary=S, per_condition=per, per_disturbance=dist, results=res, **(extra or {}))
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    log = OUT / "log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tag", "set", "mode", "ckpt", "n", "success", "cubes", "time_s", "collisions", "stalls",
                        "pipe_used", "pipe_discarded", "expert_chosen", "expert_available"])
        for st in sets:
            for m in modes:
                a = S[st][m]
                w.writerow([time.strftime("%F %T"), tag, st, m, file_hash(ckpt), a["n"], a["success"], a["cubes"],
                            a["time_s"], a["collisions"], a["stalls"], a["pipe_used"], a["pipe_discarded"],
                            a["expert"].get("chosen", 0), a["expert"].get("available", 0)])
                print(f"[{tag}] {st:6s} {m:9s} full {a['success']}/{a['n']}  cubes {a['cubes']}/{3 * a['n']}  "
                      f"{a['time_s']} s  coll {a['collisions']} stalls {a['stalls']} retries {a['retries']} "
                      f"pipe {a['pipe_used']}/{a['pipe_used'] + a['pipe_discarded']} expert {a['expert']}")
    for m in per:
        print(f"   {m}: " + "  ".join(f"{c} {v['success']}/{v['n']}" for c, v in per[m].items()))
    for m in dist:
        print(f"   {m}: " + "  ".join(f"{c} {v['success']}/{v['n']}" for c, v in dist[m].items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=["val60", "std14", "dist"])
    ap.add_argument("--modes", nargs="+", default=["full"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = override(load_config(a.config), a.set)
    validate(a.tag, a.sets, a.modes, cfg, a.ckpt or str(paths(cfg)["checkpoints"] / "default.pt"), a.workers,
             extra=dict(overrides=a.set))


if __name__ == "__main__":
    main()
