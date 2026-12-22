"""Replay one VALIDATION scene and print, per decision, what the planner believed next to the simulation's ground truth.

    python scripts/trace_episode.py --seed 965200 --disturb wrong_bin [--from_step 10] [--set planner.expert_weight=0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_v3 import override  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, find_pack  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.planning.mpc import VisorAgent  # noqa: E402
from visor.sim.disturb import Disturber  # noqa: E402
from visor.sim.randomize import sample_scene  # noqa: E402
from visor.sim.scene import Scene, make_reach_check  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--condition", default="standard")
    ap.add_argument("--disturb", default=None)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--pack", default="working")
    add_mode_arg(ap)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--from_step", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if 980000 <= a.seed < 990000 or a.seed >= 995000:
        sys.exit("test seeds")
    np.set_printoptions(precision=3, suppress=True)
    cfg, sc = apply_mode(load_config("config.yaml"), a.camera_mode), Scene()
    pack = find_pack(cfg, None, a.pack)
    cfg, ckpt = override(pack.config(cfg), a.set), a.ckpt or pack.wm
    ag = VisorAgent(sc, cfg, WorldModelEnsemble.load(ckpt) if a.mode == "full" else None, mode=a.mode, seed=a.seed + 17)
    if a.disturb:
        ag.disturber = Disturber(a.disturb, a.seed)
    n = [0]

    def show(agent, best, info, obs, g):
        n[0] += 1
        if n[0] < a.from_step:
            return
        s = agent.sc.scene
        b = s.world_to_base(s.cube_pos())
        cmd = agent.sc.ik.fk(agent.sc.ctrl[:5])[0]
        mm = lambda v: np.round(1000 * np.asarray(v)).astype(int).tolist()
        print(f"{n[0]:3d} {best.describe():14s} {best.source[:6]:6s} g{mm(g)} cmd_z {1000 * cmd[2]:.0f} jaw {obs.joints[5]:.2f}/{agent.sc.ctrl[5]:.2f} "
              f"held {obs.held.astype(int)} true {s.held().astype(int)} seen {obs.cube_visible.astype(int)} "
              f"believed {mm(obs.cube_pos)} true {mm(b)}", flush=True)
    ag.on_decision = show
    r = ag.run_episode(sample_scene(a.seed, a.condition, make_reach_check(sc)))
    print({k: r[k] for k in ("success", "cubes_correct", "sim_time_s", "plan_steps", "stalls", "observe_actions", "collisions", "disturbance", "end")})
