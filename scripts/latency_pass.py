"""Single-process planning-latency pass over the scenes of a stored v5 validation / test run.

Parallel pools inflate decision times 4-5x (cores shared by 10 workers, each also rendering). The planner is
deterministic in offline evaluation, so re-running the same scenes in ONE worker gives the same decisions with honest
timing. The pass checks that the outcomes match (success, cubes, plan steps, simulated time) and stores per-decision
planner latency and end-to-end latency (camera look + plan) per row.

    python scripts/latency_pass.py results/v5/val/baseline_v4_overhead_wrist.json [--sets official mixed] [--arms full]
Writes <input>_latency.json next to the input: rows (trial id, condition, block, decision_ms, e2e_ms) + per-condition table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=["full"])
    ap.add_argument("--config", default=None, help="config the run used (default: from the run's pack)")
    a = ap.parse_args()
    os.environ.setdefault("VISOR_QUIET", "1")
    from validate_v3 import override
    from validate_v5 import resolve
    from visor.eval.run_eval import run_jobs
    from visor.finale import simrun
    from visor.paths import load_config
    src = Path(a.src)
    d = json.loads(src.read_text())
    cfg = load_config(ROOT / (a.config or "config.yaml"))
    cfg["camera_mode"] = d["camera_mode"]
    cfgs, ck = resolve(cfg, d.get("pack", "working"), None)
    for c in cfgs.values():
        override(c, list(d.get("overrides") or []))
    rows = [r for r in d["rows"] if r.get("arm") in a.arms and (a.sets is None or r.get("set") in a.sets)]
    keep = ("seed", "condition", "mode", "wm", "tag", "set", "trial_id", "block", "arm", "backend", "gaps_level", "disturb",
            "nominal_base", "wrist_fault")
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_latency"
    jobs = [dict({k: r[k] for k in keep if k in r}, run_id=run_id, episode_id=k) for k, r in enumerate(rows)]
    t0 = time.time()
    new = [simrun.slim(x) for x in run_jobs(jobs, cfgs["default"], ck, 1, cfgs)]
    new.sort(key=lambda x: x["episode_id"])
    same = 0
    for r, n in zip(rows, new):
        ok = (r["success"], r["cubes_correct"], r["plan_steps"], round(r["sim_time_s"], 3)) == \
             (n["success"], n["cubes_correct"], n["plan_steps"], round(n["sim_time_s"], 3))
        same += ok
        n["matches_pool_run"] = ok
    tab = {}
    for blk in sorted({n["block"] for n in new}):
        B = [n for n in new if n["block"] == blk]
        tab[blk] = {c: dict(planner=simrun._lat([n for n in B if n["condition"] == c]),
                            e2e=simrun._lat([n for n in B if n["condition"] == c], "e2e_ms"))
                    for c in sorted({n["condition"] for n in B})}
        tab[blk]["all"] = dict(planner=simrun._lat(B), e2e=simrun._lat(B, "e2e_ms"))
    out = dict(source=str(src), camera_mode=d["camera_mode"], workers=1, seconds=round(time.time() - t0), episodes=len(new),
               identical_outcomes=same, per_condition=tab,
               rows=[{k: n.get(k) for k in ("trial_id", "seed", "condition", "block", "set", "arm", "decision_ms", "e2e_ms",
                                            "matches_pool_run")} for n in new])
    dst = src.with_name(src.stem + "_latency.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"[latency] {dst}: {same}/{len(new)} outcomes identical to the pool run, {out['seconds']} s")
    for blk, T in tab.items():
        for c, v in T.items():
            print(f"   {blk:9s} {c:16s} planner {v['planner']['mean']}/{v['planner']['p95']}/{v['planner']['max']} ms  "
                  f"e2e {v['e2e']['mean']}/{v['e2e']['p95']} ms  (n={v['planner']['n']})")


if __name__ == "__main__":
    main()
