"""Collect practice episodes on the real SO-101 (or on Mock hardware standing in for it).

    python scripts/collect_real.py --n 60                       # real arm: typed confirmation, slow unless unlocked
    python scripts/collect_real.py --backend mock --n 20        # identical code path on Mock hardware

Policies alternate per episode: the scripted expert on real perception with failure injection (18 %), and the
planner with 20 % exploration. Episodes are written in the sim episode format (``visor.data.real_record``) to
data/real/episodes (data/mock_real/episodes for Mock) and listed in <dir>/collection.json.

Resetting between episodes: manual (the operator re-lays the scene from the next layout template; on Mock the
"operator" does it) — the spec's fallback, because the self-reset routine (upgrade F, ``--self_reset``) is not
reliable at picking cubes out of bins yet. Every ``--condition_every`` episodes the operator is asked to change the
lighting / table surface / base position.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_real import build_backend, confirm, read_unlock  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, load_mode  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

PROMPTS = ["change the lighting (lamp on/off, curtains)", "change the table surface (cloth / paper / board)",
           "move the arm base 2-4 cm and re-run scripts/hw_calibrate.py base", "standard set-up"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=941000, help="layout seeds (practice; 940000-940999 are the real test protocol)")
    ap.add_argument("--out", default=None, help="data folder (default: data/real or data/mock_real)")
    ap.add_argument("--explore", type=float, default=0.2)
    ap.add_argument("--failure_rate", type=float, default=0.18)
    ap.add_argument("--self_reset", action="store_true", help="experimental un-sort routine instead of manual reset")
    ap.add_argument("--condition_every", type=int, default=10)
    ap.add_argument("--max_plan_steps", type=int, default=90)
    ap.add_argument("--config", default="config.yaml")
    add_mode_arg(ap)
    a = ap.parse_args()
    cfg = apply_mode(load_config(a.config), a.camera_mode)
    pack, cfg, wm, fallback = load_mode(cfg)
    P = paths(cfg)
    cfg["planner"] = dict(cfg["planner"], max_plan_steps=a.max_plan_steps)
    calib_dir = Path(cfg.get("hw", {}).get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else "")
    a.slow = not read_unlock(calib_dir).get("unlocked", False)
    if a.backend == "real":
        confirm("MOVE", f"Autonomous practice: the arm WILL MOVE for {a.n} episodes "
                f"({'slow' if a.slow else 'normal'} speed, through the safety layer). Stay out of the workspace "
                "while it runs; keep the power switch within reach.")
    from visor.control.self_reset import SelfReset
    from visor.data.real_record import RealStepRecorder
    from visor.planning.mpc import VisorAgent
    from visor.hw.camera_guard import camera_down, describe, sample_real
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check

    be, calib_dir = build_backend(a, cfg)
    out_dir = Path(a.out or ("data/mock_real" if a.backend == "mock" else "data/real")) / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "collection.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    k0 = len(list(out_dir.glob("ep_*.npz")))
    base = json.loads((calib_dir / "base_pose.json").read_text())["base"] if (calib_dir / "base_pose.json").exists() \
        else None
    try:
        if a.backend == "real":
            be.safety.connect()
        down = camera_down(cfg.get("hw", {}), a.backend == "real")      # camera hangs down: nothing close to the base
        for ep in range(a.n):
            idx = k0 + ep
            seed = a.seed + idx
            policy = "expert" if ep % 2 == 0 else "planner"
            chk = be.world.scene if be.world is not None else None
            scfg = sample_real(seed, "standard") if down else sample_scene(seed, "standard", make_reach_check(chk) if chk is not None else None)
            if a.backend == "real" and not (a.self_reset and ep > 0):
                if ep % a.condition_every == 0 and ep > 0:
                    print("Operator:", PROMPTS[(ep // a.condition_every - 1) % len(PROMPTS)])
                input(f"[{ep + 1}/{a.n}] lay out seed {seed}:\n{describe(scfg)}\nthen press Enter (workspace clear)...")
            agent = VisorAgent(be, cfg, wm if policy == "planner" else None,
                               mode="full" if policy == "planner" else "scripted", seed=seed)
            if policy == "planner":
                agent.explore_eps = a.explore
                agent.fallback = fallback
            else:
                agent.expert.failure_rate = a.failure_rate
            rec = RealStepRecorder()
            agent.recorder = rec
            t0 = time.time()
            s = agent.run_episode(scfg, episode_id=idx)
            arr = rec.arrays(agent)
            if a.backend == "real":
                ans = input("How many cubes are in their matching bins? [0-3] ").strip()
                n_ok = int(ans) if ans.isdigit() else int(s["cubes_correct"])
            else:
                n_ok = int(s["cubes_correct"])            # Mock: scored by the hidden world (= the operator's look)
            est = agent.est
            meta = dict(seed=seed, condition="standard", source=f"{a.backend}_real", policy=policy,
                        scene_config=dict(scfg.to_dict(), base=list(map(float, est.base)),
                                          bin_xy=np.asarray(est.bins_world).round(5).tolist()),
                        scene_config_id=f"{a.backend}_{seed}", success=bool(n_ok == 3), n_sorted=n_ok,
                        camera_mode=s["camera_mode"], steps=len(arr["target"]), estops=int(s["estops"]), explore_eps=a.explore if policy == "planner"
                        else 0.0, wall_s=round(time.time() - t0, 1),
                        safety={k: int(v) for k, v in be.safety.counts.items() if v} if be.safety else {})
            arr["meta"] = np.array(json.dumps(meta))
            np.savez_compressed(out_dir / f"ep_{idx:04d}.npz", **arr)
            log.append(meta)
            log_path.write_text(json.dumps(log, indent=1))
            print(f"[collect_real] ep {idx} {policy:7s} cubes {n_ok}/3 steps {meta['steps']} ({meta['wall_s']} s)",
                  flush=True)
            if a.self_reset and be.world is None:
                print("[collect_real] self-reset:", SelfReset(agent, seed).run())
    finally:
        if be.safety is not None:
            be.safety.stop(True, "collect_real exit")
    ok = sum(m["n_sorted"] == 3 for m in log)
    print(f"[collect_real] {len(log)} episodes in {out_dir} ({ok} full sorts)")


if __name__ == "__main__":
    main()
