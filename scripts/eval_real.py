"""Real-arm evaluation (docs/REAL_EVAL_PROTOCOL.md): the sim test structure on the physical SO-101.

    python scripts/eval_real.py --part generalization        # 25 trials (5 std, 5 layout, 5 light, 5 surface, 3 base, 2 combined)
    python scripts/eval_real.py --part ablation              # 10 paired scenes: full vs prediction-disabled
    python scripts/eval_real.py --part norecal               # base relocated, only the automatic wiggle calibration
    add --backend mock to rehearse the protocol on Mock hardware (operator steps are simulated)

For every trial the script shows where to place each cube and bin (layout from the seed; the printed
templates in docs/print/layout_templates.pdf cover the first ten), prompts the lighting / surface / base change,
runs the episode hands-off (no human help allowed: touching the scene during a trial marks it INVALID), then scores
from the final camera image + the operator's confirmation. Everything is logged to results/v3/real_eval/.
Seeds: 940000+ (the real-protocol range; never used for training or tuning).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_real import build_backend, confirm, read_unlock  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, load_mode  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402

PLAN = {"generalization": [("standard", 5), ("layout", 5), ("lighting", 5), ("surface", 5), ("base_relocation", 3),
                           ("combined", 2)],
        "ablation": [("standard", 10)],
        "norecal": [("base_relocation", 5)]}
OPERATOR = {"lighting": "change the lighting (desk lamp from the side / dimmer / warm bulb)",
            "surface": "change the table surface (wood board / grey paper / patterned cloth)",
            "base_relocation": "move the arm base by the offset shown (do NOT recalibrate)",
            "combined": "change lighting AND surface AND move the base as shown (do NOT recalibrate)"}


def describe_layout(scfg) -> str:
    bx, by, byaw = scfg.base
    lines = [f"  base: move by dx={1000 * (bx - 0.0):+.0f} mm, dy={1000 * (by - 0.22):+.0f} mm, "
             f"yaw={math.degrees(byaw):+.1f} deg from the nominal mark" if abs(bx) + abs(by - 0.22) > 1e-3 else
             "  base: nominal mark"]
    for name, xy in zip(("red", "green", "blue"), scfg.bin_xy):
        lines.append(f"  {name:5s} bin centre at x={1000 * xy[0]:+.0f} mm, y={1000 * xy[1]:+.0f} mm (table frame)")
    for name, xy, yaw in zip(("red", "green", "blue"), scfg.cube_xy, scfg.cube_yaw):
        lines.append(f"  {name:5s} cube at x={1000 * xy[0]:+.0f} mm, y={1000 * xy[1]:+.0f} mm, "
                     f"yaw {math.degrees(yaw):+.0f} deg")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list(PLAN), required=True)
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ckpt", default=None, help="world model (default: the model set of the camera mode)")
    ap.add_argument("--max_trials", type=int, default=None)
    add_mode_arg(ap)
    a = ap.parse_args()
    cfg = apply_mode(load_config(a.config), a.camera_mode)
    pack, cfg, wm, fallback = load_mode(cfg, ckpt=a.ckpt)
    P = paths(cfg)
    calib_dir = Path(cfg.get("hw", {}).get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else "")
    a.slow = not read_unlock(calib_dir).get("unlocked", False)
    if a.backend == "real":
        if a.slow:
            sys.exit("Real evaluation runs at normal speed: unlock first (scripts/run_real.py --real --slow x3).")
        confirm("MOVE", f"Real evaluation ({a.part}). The arm WILL MOVE. No human help during a trial.")
    from visor.planning.mpc import VisorAgent
    from visor.hw.camera_guard import camera_down, sample_real
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check

    be, calib_dir = build_backend(a, cfg)
    out = P["results"] / "real_eval" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.backend}_{pack.mode}_{a.part}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    seed0 = {"generalization": 940100, "ablation": 940300, "norecal": 940500}[a.part]
    jobs = []
    k = 0
    for cond, n in PLAN[a.part]:
        for _ in range(n):
            modes = ["full", "random"] if a.part == "ablation" else ["full"]
            for m in modes:
                jobs.append((seed0 + k, cond, m))
            k += 1
    if a.max_trials:
        jobs = jobs[:a.max_trials]
    try:
        if a.backend == "real":
            be.safety.connect()
        down = camera_down(cfg.get("hw", {}), a.backend == "real")      # camera hangs down: nothing close to the base
        for t, (seed, cond, mode) in enumerate(jobs):
            chk = be.world.scene if be.world is not None else None
            scfg = sample_real(seed, cond) if down else sample_scene(seed, cond, make_reach_check(chk) if chk is not None else None)
            print(f"\n=== trial {t + 1}/{len(jobs)}  seed {seed}  {cond}  mode={mode} ===\n{describe_layout(scfg)}")
            if cond in OPERATOR:
                print("  operator:", OPERATOR[cond])
            if a.backend == "real":
                input("Set the scene exactly as listed, step back, press Enter (hands off until the arm parks)...")
            agent = VisorAgent(be, cfg, wm if mode == "full" else None, mode=mode, seed=seed)
            agent.fallback = fallback
            # every trial measures the base with the wiggle: a stored pose misses the joint zero errors (DECISIONS.md)
            s = agent.run_episode(scfg, episode_id=t)
            auto = int(s["cubes_correct"]) if be.world is not None else int(agent.observe(fresh=True)[0].sorted_mask.sum())
            if a.backend == "real":
                print(f"camera says {auto}/3 cubes sorted")
                ans = input("Operator: cubes in matching bins [0-3], or 'x' if someone touched the scene: ").strip()
                valid = ans != "x"
                cubes = int(ans) if ans.isdigit() else auto
            else:
                valid, cubes = True, auto
            row = dict(trial=t, seed=seed, condition=cond, mode=mode, valid=valid, cubes=cubes, success=cubes == 3,
                       camera_cubes=auto, time_s=round(float(s["sim_time_s"]), 1), retries=s["retries"],
                       estops=s["estops"], surprises=s["surprises"], stalls=s.get("stalls", 0),
                       latency_mean_ms=round(s["latency_mean_ms"], 1), latency_p95_ms=round(s["latency_p95_ms"], 1),
                       calib=s.get("calib", {}), fallback=s["fallback"])
            trials.append(row)
            out.write_text(json.dumps(dict(part=a.part, backend=a.backend, camera_mode=pack.mode, checkpoint=wm.checkpoint_id, trials=trials), indent=1, default=float))
            print("[eval_real]", {k: row[k] for k in ("seed", "condition", "mode", "cubes", "time_s", "valid")})
    finally:
        if be.safety is not None:
            be.safety.stop(True, "eval_real exit")
    v = [r for r in trials if r["valid"]]
    print(f"[eval_real] {a.part}: {sum(r['success'] for r in v)}/{len(v)} full sorts, "
          f"{sum(r['cubes'] for r in v)}/{3 * len(v)} cubes -> {out}")


if __name__ == "__main__":
    main()
