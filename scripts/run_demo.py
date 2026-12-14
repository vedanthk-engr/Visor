"""VISOR demo.

Headless dashboard video:   python scripts/run_demo.py --condition combined --out outputs/demo_dashboard.mp4
Surprise demo:              python scripts/run_demo.py --perturb --out outputs/demo_surprise.mp4
Live interactive viewer:    python scripts/run_demo.py --viewer        (macOS: mjpython scripts/run_demo.py --viewer)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import yaml

from visor.logging.jsonl_logger import JsonlLogger
from visor.models.ensemble import WorldModelEnsemble
from visor.planning.mpc import VisorAgent
from visor.sim.randomize import sample_scene
from visor.sim.scene import Scene, make_reach_check
from visor.viz.dashboard import Dashboard


def pick_checkpoint() -> str:
    """The world model for the arm selected by VISOR_ROBOT (so101 = v2 default, so100 = v1)."""
    from visor.robot_spec import SPEC
    cands = (("checkpoints/frozen/v2/visor_wm.pt", "checkpoints/v2/default.pt") if SPEC.name == "so101"
             else ("checkpoints/frozen/v1/visor_wm.pt", "checkpoints/default.pt"))
    for p in cands:
        if Path(p).exists():
            return p
    raise FileNotFoundError("no world-model checkpoint: run scripts/train.py first")


def headless(a, cfg):
    sc = Scene()
    wm = WorldModelEnsemble.load(pick_checkpoint()) if a.mode == "full" else None
    seed = a.seed if a.seed is not None else int(time.time()) % 100000 + 950000
    scfg = sample_scene(seed, a.condition, make_reach_check(sc))
    agent = VisorAgent(sc, cfg, wm, mode=a.mode, logger=JsonlLogger("demo_" + Path(a.out).stem), seed=seed)
    dash = Dashboard(every=2)
    agent.on_plan = dash.on_plan
    agent.on_control_step = dash.on_control_step
    if a.perturb:
        agent.perturb = {}
    s = agent.run_episode(scfg, episode_id=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    dash.save(a.out, fps=10)
    s.pop("history", None)
    if a.perturb:
        s["perturb"] = agent.perturb
    print(json.dumps(s, indent=1, default=str))
    json.dump(s, open(Path(a.out).with_suffix(".json"), "w"), indent=1, default=str)


def viewer(a, cfg):
    import cv2
    import mujoco
    import mujoco.viewer

    from visor.viz.imagination import add_viewer_geoms

    sc = Scene()
    wm = WorldModelEnsemble.load(pick_checkpoint())
    dash = Dashboard()
    state = {"futures": []}
    with mujoco.viewer.launch_passive(sc.m, sc.d) as v:
        v.cam.lookat[:] = [0, 0.05, 0.05]
        v.cam.distance = 0.85
        v.cam.elevation = -50
        v.cam.azimuth = 90
        k = 0
        while v.is_running():
            seed = 960000 + int(time.time()) % 10000 + k
            cond = a.condition if a.condition != "random" else ["standard", "layout", "lighting", "surface",
                                                                  "base_relocation", "combined"][k % 6]
            scfg = sample_scene(seed, cond, make_reach_check(sc))
            agent = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
            t_last = [time.time()]

            def on_plan(ag, rec):
                dash.on_plan(ag, rec)
                state["futures"] = dash.futures

            def on_step(ag):
                if not v.is_running():
                    raise KeyboardInterrupt
                with v.lock():
                    add_viewer_geoms(v.user_scn, state["futures"])
                v.sync()
                dash.k += 1
                if dash.k % 4 == 0:
                    panel = dash.compose(ag)[:, :, ::-1]
                    cv2.imshow("VISOR HUD (imagination / confidence / surprise)", cv2.resize(panel, (960, 540)))
                    cv2.waitKey(1)
                dt = sc.dt - (time.time() - t_last[0])
                if dt > 0:
                    time.sleep(dt)
                t_last[0] = time.time()

            agent.on_plan = on_plan
            agent.on_control_step = on_step
            try:
                s = agent.run_episode(scfg, episode_id=k)
                print(f"[viewer] episode {k} {cond}: success={s['success']} cubes={s['cubes_correct']}/3 "
                      f"time={s['sim_time_s']:.1f}s surprises={s['surprises']}", flush=True)
            except KeyboardInterrupt:
                break
            for _ in range(40):
                if not v.is_running():
                    break
                v.sync()
                time.sleep(0.05)
            k += 1
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="combined")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--mode", default="full", choices=["full", "random", "scripted"])
    ap.add_argument("--out", default="outputs/demo_dashboard.mp4")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    from visor.paths import load_config
    cfg = load_config("config.yaml")
    if a.viewer:
        viewer(a, cfg)
    else:
        headless(a, cfg)


if __name__ == "__main__":
    main()
