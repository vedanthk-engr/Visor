"""Pause between chunks, profiled per decision (Stage 2): what the arm waits for between the end of one chunk and the
first target of the next.

    python scripts/pause_profile.py --backend sim  --n 6 --out results/v5/perf/pause_sim.json
    python scripts/pause_profile.py --backend mock --n 4 --out results/v5/perf/pause_mock.json
    python scripts/pause_profile.py --backend sim --set planner.pipeline_after_grasp=false   # one change at a time

Single process, validation seeds (1050000+, cycled conditions), both camera modes. Per decision it records whether the
look was taken early (during the last 100 ms of the running chunk), the camera look, the log write, the plan (or the
check of the decision planned ahead), the pause and the rest (bookkeeping). Writes per-decision rows + a summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]


def setkey(cfg: dict, kv: str) -> None:
    k, v = kv.split("=", 1)
    d = cfg
    *path, last = k.split(".")
    for p in path:
        d = d.setdefault(p, {})
    d[last] = json.loads(v) if v not in ("true", "false") else v == "true"


def pct(x, q):
    return round(float(np.percentile(x, q)), 1) if len(x) else None


def summarize(rows: list[dict]) -> dict:
    P = [r for r in rows if r["paused"]]
    out = dict(decisions=len(rows), pauses=len(P),
               pause=dict(mean=round(float(np.mean([r["pause_ms"] for r in P])), 1) if P else None,
                          p50=pct([r["pause_ms"] for r in P], 50), p95=pct([r["pause_ms"] for r in P], 95), max=pct([r["pause_ms"] for r in P], 100)),
               pause_arm=dict(mean=round(float(np.mean([r["pause_arm_ms"] for r in P])), 1) if P else None,
                              p50=pct([r["pause_arm_ms"] for r in P], 50), p95=pct([r["pause_arm_ms"] for r in P], 95), max=pct([r["pause_arm_ms"] for r in P], 100)))
    groups = defaultdict(list)
    for r in P:
        groups["early look" if r["early"] else ("fresh look, checked plan-ahead" if r["pipelined"] else "fresh look, full plan")].append(r)
    out["by_kind"] = {k: dict(n=len(v), share=round(len(v) / len(P), 3), pause_p50=pct([r["pause_ms"] for r in v], 50),
                              pause_p95=pct([r["pause_ms"] for r in v], 95),
                              arm_p95=pct([r["pause_arm_ms"] for r in v], 95), camera_p50=pct([r["camera_ms"] for r in v], 50),
                              observe_p50=pct([r["observe_ms"] for r in v], 50), observe_p95=pct([r["observe_ms"] for r in v], 95),
                              plan_p50=pct([r["plan_wall_ms"] for r in v], 50), plan_p95=pct([r["plan_wall_ms"] for r in v], 95),
                              log_p95=pct([r["log_ms"] for r in v], 95), pre_p95=pct([r.get("pre_ms", 0) for r in v], 95),
                              post_p95=pct([r.get("post_ms", 0) for r in v], 95),
                              after_kind=dict(sorted({k2: sum(1 for r in v if r["prev_kind"] == k2) for k2 in {r["prev_kind"] for r in v}}.items())))
                      for k, v in groups.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "mock"], default="sim")
    ap.add_argument("--modes", nargs="*", default=["overhead_wrist", "overhead_only"])
    ap.add_argument("--n", type=int, default=6, help="episodes per mode")
    ap.add_argument("--seed", type=int, default=1050500, help="validation range (1050000+)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (one change at a time)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    os.environ.setdefault("VISOR_QUIET", "1")
    from visor.modes import apply_mode, load_mode
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    seeds = [a.seed + 10 * k for k in range(a.n)]
    guard_validation(seeds)
    res = dict(backend=a.backend, overrides=a.set, seeds=seeds, modes={}, machine=os.environ.get("COMPUTERNAME", "?"),
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    for mode in a.modes:
        cfg = apply_mode(load_config(a.config), mode)
        for kv in a.set:
            setkey(cfg, kv)
        pack, cfg, wm, fallback = load_mode(cfg)
        if a.backend == "sim":
            from visor.sim.scene import Scene
            be = Scene()
        else:
            from run_real import build_backend
            be, _ = build_backend(argparse.Namespace(backend="mock", mock_seed=0, slow=False, wrist_fault=None), cfg)
            be.safety.connect()
        rows, eps = [], []
        for k, sd in enumerate(seeds):
            scfg = sample_scene(sd, CONDS[k % len(CONDS)])
            agent = VisorAgent(be, cfg, wm, seed=sd + 17)
            if fallback is not None and mode == "overhead_wrist":
                agent.fallback = fallback
            t0 = time.time()
            s = agent.run_episode(scfg, episode_id=k)
            prev = None
            for h in s["history"]:
                if "pause_ms" in h:
                    rows.append(dict(seed=sd, condition=scfg.condition, step=h["step"], kind=h["kind"], prev_kind=prev, early=h.get("early", False),
                                     pipelined=h.get("pipelined", False), paused=h.get("paused", False), pause_ms=round(h["pause_ms"], 2),
                                     observe_ms=round(h.get("observe_ms", 0.0), 2), log_ms=h.get("log_ms", 0.0), plan_wall_ms=h.get("plan_wall_ms", 0.0),
                                     latency_ms=round(h["latency_ms"], 2), pre_ms=h.get("pre_ms", 0.0), post_ms=h.get("post_ms", 0.0),
                                     camera_ms=h.get("camera_ms", 0.0), pause_arm_ms=h.get("pause_arm_ms", 0.0)))
                prev = h["kind"]
            eps.append(dict(seed=sd, condition=scfg.condition, success=s["success"], cubes=s["cubes_correct"], plan_steps=s["plan_steps"],
                            sim_time_s=round(s["sim_time_s"], 2), pause_p95_ms=round(s["pause_p95_ms"], 1), pause_arm_p95_ms=round(s.get("pause_arm_p95_ms", 0), 1), wall_s=round(time.time() - t0, 1)))
            print(f"[pause] {a.backend} {mode} {sd} {scfg.condition}: {s['cubes_correct']}/3, pause p95 {s['pause_p95_ms']:.0f} ms (without camera capture {s.get('pause_arm_p95_ms', 0):.0f} ms)", flush=True)
        if a.backend == "mock":
            be.safety.stop(True, "pause_profile done")
        res["modes"][mode] = dict(episodes=eps, summary=summarize(rows), rows=rows)
        sm = res["modes"][mode]["summary"]
        print(f"[pause] {mode}: pause p50 {sm['pause']['p50']} / p95 {sm['pause']['p95']} ms over {sm['pauses']} pauses; "
              f"without camera capture p50 {sm['pause_arm']['p50']} / p95 {sm['pause_arm']['p95']} ms")
        for k, v in sm["by_kind"].items():
            print(f"[pause]    {k:24s} {v['n']:4d} ({100 * v['share']:.0f} %)  pause p95 {v['pause_p95']} (arm {v['arm_p95']}, camera p50 {v['camera_p50']})  observe p95 {v['observe_p95']}  plan p95 {v['plan_p95']}  pre {v['pre_p95']}  post {v['post_p95']}  after {v['after_kind']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"[pause] -> {a.out}")


if __name__ == "__main__":
    main()
