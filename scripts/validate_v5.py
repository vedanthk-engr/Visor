"""v5 validation on the finale-mirror scenes (selection only; never test seeds - enforced by visor.seeds).

    python scripts/validate_v5.py --tag NAME [--camera-mode overhead_wrist] [--sets official mixed dist wrist hard mock]
                                  [--modes full scripted] [--pack working|frozen|v4|FOLDER] [--ckpt PATH] [--set a.b=1 ...]
                                  [--config config.yaml]

Sets (all from the v5 validation ranges or older validation ranges):
  official  ps_official at 1050000: 25 standard + 25 changed (layout, lighting, surface, base, combined) + 10 ablation pairs
  mixed     ps_mixed at 1050000: 25 mixed scenes (v4 proportions); the ablation pairs are shared with ``official``
  dist      disturbance validation 1070000+ (8 types x 3)
  wrist     v4's wrist-critical validation 965000+ (6 types x 5)
  hard      v5 harder wrist-critical suite 1060000+ (visor.sim.disturb.HARD_TYPES x 5)
  mock      10 Mock-hardware episodes 1080000+
  contact   the official/mixed scenes that collided in an earlier v5 run (s2_*, s3_*), x3
Writes results/v5/val/<tag>.json (rows + PS tables) and one line per (set, arm) to results/v5/val/log.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from validate_v3 import override  # noqa: E402
from visor.cameras import mode_of  # noqa: E402
from visor.finale import simrun  # noqa: E402
from visor.finale.protocol import Trial, make_trials  # noqa: E402
from visor.models.ensemble import file_hash  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, find_pack  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.seeds import guard_validation  # noqa: E402

OUT = ROOT / "results" / "v5" / "val"
BASE = 1050000


def trials_for(name: str) -> list[Trial]:
    from visor.sim.disturb import TYPES, WRIST_TYPES
    if name == "official":
        return make_trials("ps_official", BASE, prefix="V")
    if name == "mixed":
        return [t for t in make_trials("ps_mixed", BASE, prefix="V") if t.block == "mixed"]
    if name == "dist":
        return [Trial(f"VD{ti}{k}", "disturb", "standard", 1070000 + 1000 * ti + 100 * k) for ti, t in enumerate(TYPES) for k in range(3)]
    if name == "wrist":
        return [Trial(f"VW{ti}{k}", "wrist", "standard", 965000 + 100 * ti + 10 * k) for ti, t in enumerate(WRIST_TYPES) for k in range(5)]
    if name == "hard":
        from visor.sim.disturb import HARD_TYPES
        return [Trial(f"VH{ti}{k}", "hard", "standard", 1060000 + 100 * ti + 10 * k) for ti, t in enumerate(HARD_TYPES) for k in range(5)]
    if name == "mock":
        return [Trial(f"VK{k:02d}", "mock", "standard", 1080000 + 100 * k) for k in range(10)]
    if name == "contact":
        # v5 Stage 3: every official/mixed validation scene that produced a collision in an earlier v5 run, three times
        # (collisions there depend on timing, so a single pass is too noisy to compare settings)
        seen = {}
        for f in sorted(OUT.glob("s[23]_*.json")):
            for r in json.loads(f.read_text()).get("rows", []):
                if r.get("collision") and r.get("set") in ("official", "mixed") and r.get("block") != "ablation":
                    seen[(int(r["seed"]), r["condition"])] = 1
        return [Trial(f"VC{s % 100000:05d}{c[:2]}{k}", "contact", c, s) for (s, c) in sorted(seen) for k in range(3)]
    raise ValueError(name)


def disturb_of(name: str, t: Trial) -> str | None:
    from visor.sim.disturb import TYPES, WRIST_TYPES
    if name == "dist":
        return TYPES[int(t.trial_id[2])]
    if name == "wrist":
        return WRIST_TYPES[int(t.trial_id[2])]
    if name == "hard":
        from visor.sim.disturb import HARD_TYPES
        return HARD_TYPES[int(t.trial_id[2])]
    return None


def resolve(cfg: dict, pack: str, ckpt: str | None):
    """(configs, checkpoints) for run_jobs: the mode's model set and, for overhead_wrist, its overhead_only fallback."""
    mode = mode_of(cfg)
    if pack == "v4":
        import yaml
        base = yaml.safe_load(open(ROOT / "checkpoints/frozen/v4/config.yaml", encoding="utf-8"))
        base["camera_mode"] = mode
        cfg, pack = base, "frozen"
    cfgs, ck = {}, {}
    p = find_pack(cfg, mode, pack)
    cfgs["default"], ck["default"] = p.config(cfg), ckpt or p.wm
    if mode == "overhead_wrist":
        f = find_pack(cfg, "overhead_only", pack if pack in ("working", "frozen", "auto") else "auto")
        cfgs["fallback"], ck["fallback"] = f.config(cfg), f.wm
    return cfgs, ck


def build_jobs(sets, arms, run_id):
    jobs = []
    for st in sets:
        ts = trials_for(st)
        guard_validation([t.seed for t in ts])
        for t in ts:
            t_arms = t.arms if t.block == "ablation" else arms
            backend = "mock" if st == "mock" else "sim"
            for j in simrun.jobs_for([Trial(t.trial_id, t.block, t.condition, t.seed, t_arms)], run_id, backend):
                j["set"] = st
                d = disturb_of(st, t)
                if d:
                    j["disturb"] = d
                jobs.append(j)
    for k, j in enumerate(jobs):
        j["episode_id"] = k
    return jobs


def validate(tag: str, sets, arms, cfg: dict, pack: str = "working", ckpt: str | None = None, workers: int = 10,
             kvs=(), extra=None, write=True) -> dict:
    from visor.eval.run_eval import run_jobs
    os.environ.setdefault("VISOR_QUIET", "1")
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_v5val_{tag}"
    cfgs, ck = resolve(cfg, pack, ckpt)
    for c in cfgs.values():
        override(c, list(kvs))
    jobs = build_jobs(sets, arms, run_id)
    t0 = time.time()
    rows = [simrun.slim(r) for r in run_jobs(jobs, cfgs["default"], ck, workers, cfgs)]
    tables = {}
    for st in sets:
        R = [r for r in rows if r["set"] == st]
        tables[st] = {a: simrun.summarize(R, a) for a in sorted({r["arm"] for r in R} - {"random"})}
    out = dict(tag=tag, run_id=run_id, camera_mode=mode_of(cfgs["default"]), pack=pack, ckpt=ck["default"], ckpt_sha=file_hash(ck["default"]),
               seconds=round(time.time() - t0), workers=workers, overrides=list(kvs), tables=tables, rows=rows, **(extra or {}))
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
        log = OUT / "log.csv"
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "tag", "camera_mode", "set", "arm", "ckpt", "n", "success", "cubes", "time_s", "contact_light",
                            "collision", "safety_hold", "retries", "lat_mean", "lat_p95", "overrides"])
            for st, T in tables.items():
                for a, S in T.items():
                    for b, A in S["blocks"].items():
                        if b == "ablation":
                            continue
                        w.writerow([time.strftime("%F %T"), tag, out["camera_mode"], f"{st}:{b}", a, out["ckpt_sha"], A["n"], A["success"], A["cubes"],
                                    A["time_s"], A["contact_light"], A["collision"], A["safety_hold"], A["retries"], A["latency"]["mean"],
                                    A["latency"]["p95"], " ".join(kvs)])
    for st, T in tables.items():
        for a, S in T.items():
            for b, A in S["blocks"].items():
                print(f"[{tag}] {out['camera_mode']:14s} {st:8s} {b:9s} {a:8s} full {A['success']}/{A['n']} cubes {A['cubes']}/{3 * A['n']} "
                      f"{A['time_s']} s  light {A['contact_light']} coll {A['collision']} hold {A['safety_hold']} retries {A['retries']} "
                      f"lat {A['latency']['mean']}/{A['latency']['p95']} ms", flush=True)
            if S.get("ablation"):
                ab = S["ablation"]
                print(f"[{tag}]   ablation full {ab['full']}/10 vs off {ab['off']}/10 (p={ab['p_mcnemar']})")
            if S.get("score_estimate"):
                print(f"[{tag}]   score estimate {S['score_estimate']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    add_mode_arg(ap)
    ap.add_argument("--sets", nargs="+", default=["official", "mixed"])
    ap.add_argument("--modes", nargs="+", default=["full"])
    ap.add_argument("--pack", default="working")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = apply_mode(load_config(ROOT / a.config), a.camera_mode)
    validate(a.tag, a.sets, a.modes, cfg, a.pack, a.ckpt, a.workers, a.set)


if __name__ == "__main__":
    main()
