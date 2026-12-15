"""Per-stage timing of planner decisions (single process, no other load): python scripts/profile_decision.py --tag NAME

Wraps the functions of the decision path with wall-clock timers (inclusive) and runs whole validation episodes in pure
sim. Writes <out>/decision_<tag>.json with mean / p50 / p95 per stage and per decision.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Timers:
    def __init__(self):
        self.cur, self.rows = defaultdict(float), []

    def wrap(self, obj, name: str, label: str) -> None:
        if not hasattr(obj, name):
            return
        fn = getattr(obj, name)

        @functools.wraps(fn)
        def w(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.cur[label] += 1000 * (time.perf_counter() - t)
                self.cur["n_" + label] += 1
        setattr(obj, name, w)


def stats(x) -> dict:
    x = np.asarray(x, float)
    return dict(n=len(x), mean=round(float(x.mean()), 2), p50=round(float(np.percentile(x, 50)), 2),
                p95=round(float(np.percentile(x, 95)), 2), max=round(float(x.max()), 2)) if len(x) else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out", default="results/v3/perf/baseline")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = library default)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--log", action="store_true", help="also write the JSONL decision log (as evaluation does)")
    a = ap.parse_args()
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from visor.logging.jsonl_logger import JsonlLogger
    from visor.models.ensemble import WorldModelEnsemble
    from visor.paths import load_config, paths
    from visor.planning import mpc
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check

    cfg = load_config(a.config)
    wm = WorldModelEnsemble.load(a.ckpt or str(paths(cfg)["checkpoints"] / "default.pt"))
    sc = Scene()
    T = Timers()
    agent = mpc.VisorAgent(sc, cfg, wm, mode="full", seed=17,
                           logger=JsonlLogger("profile_" + a.tag, root="logs") if a.log else None)
    T.wrap(agent, "plan", "plan_total")
    T.wrap(agent, "observe", "observe_total")
    T.wrap(agent.sc, "observe_camera", "camera_render")
    T.wrap(agent.gen, "generate", "candidates_generate")
    T.wrap(agent.gen, "resample", "candidates_cem")
    T.wrap(agent.builder.ik, "solve_robust", "ik")
    T.wrap(wm, "predict", "wm_forward")
    T.wrap(mpc, "score", "scoring")
    T.wrap(agent, "_exec", "exec_sim")
    T.wrap(agent, "_log_record", "log_record")
    rows, latencies, eps = [], [], []

    def on_plan(ag, rec):
        latencies.append(rec.latency_ms)
        rows.append(dict(T.cur))
        T.cur.clear()
    agent.on_plan = on_plan
    conds = ["standard", "layout", "combined", "lighting", "surface", "base_relocation"]
    t0 = time.perf_counter()
    for k in range(a.episodes):
        scfg = sample_scene(850000 + 100 * k, conds[k % 6], make_reach_check(sc))
        T.cur.clear()
        s = agent.run_episode(scfg, k)
        eps.append({q: s[q] for q in ("success", "cubes_correct", "plan_steps", "sim_time_s", "wall_s", "latency_mean_ms")})
        print(eps[-1], flush=True)
    keys = sorted({q for r in rows for q in r})
    res = dict(tag=a.tag, threads=torch.get_num_threads(), checkpoint=wm.checkpoint_id, kind=wm.kind,
               decision_latency_ms=stats(latencies), stages_ms={q: stats([r.get(q, 0.0) for r in rows]) for q in keys},
               episodes=eps, wall_s=round(time.perf_counter() - t0, 1),
               realtime_factor=round(sum(e["sim_time_s"] for e in eps) / sum(e["wall_s"] for e in eps), 3))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, f"decision_{a.tag}.json").write_text(json.dumps(res, indent=1))
    print("latency", res["decision_latency_ms"], "RTF", res["realtime_factor"])
    for q in keys:
        print(f"  {q:24s} {res['stages_ms'][q]}")


if __name__ == "__main__":
    main()
