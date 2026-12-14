"""Stage 15 demo videos (composed dashboard: overhead camera with imagined futures, wrist camera, decision panel,
surprise meter).

    python scripts/make_videos_v2.py [--only combined disturbance mock_hw]

  outputs/demo_v2_combined.mp4     a random `combined` scene (lighting + surface + base relocation + layout)
  outputs/demo_v2_disturbance.mp4  a cube is pushed away mid-grasp -> surprise -> recovery
  outputs/demo_v2_mock_hw.mp4      the real-arm code path on Mock hardware: shadow (commands to the twin only) -> real
Seeds come from the demo range 990000+ (not used for training, tuning or testing).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.paths import load_config  # noqa: E402
from visor.planning.mpc import VisorAgent  # noqa: E402
from visor.sim.randomize import sample_scene  # noqa: E402
from visor.sim.scene import Scene, make_reach_check  # noqa: E402
from visor.viz.dashboard import Dashboard  # noqa: E402

OUT = Path("outputs")


def ckpt() -> str:
    for p in ("checkpoints/frozen/v2/visor_wm.pt", "checkpoints/v2/default.pt"):
        if Path(p).exists():
            return p
    raise FileNotFoundError("no v2 world model")


def banner(frames, text, color=(40, 160, 255)):
    for f in frames:
        cv2.rectangle(f, (0, f.shape[0] - 34), (f.shape[1], f.shape[0]), (20, 20, 20), -1)
        cv2.putText(f, text, (14, f.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return frames


def run(agent, scfg, title, every=2):
    dash = Dashboard(title=title, every=every)
    agent.on_plan = dash.on_plan
    agent.on_control_step = dash.on_control_step
    s = agent.run_episode(scfg, episode_id=0)
    return dash, s


def save(frames, path, fps=10):
    import imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    print("wrote", path, len(frames), "frames")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["combined", "disturbance", "mock_hw"])
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    wm = WorldModelEnsemble.load(ckpt())
    summary = {}
    if "combined" in a.only:
        sc = Scene()
        for seed in range(990100, 990110):              # first demo seed whose scene is solvable; report the outcome
            scfg = sample_scene(seed, "combined", make_reach_check(sc))
            agent = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
            dash, s = run(agent, scfg, "V.I.S.O.R. v2 (SO-101)")
            summary["combined"] = dict(seed=seed, success=s["success"], cubes=s["cubes_correct"],
                                       time_s=round(s["sim_time_s"], 1), surprises=s["surprises"])
            break
        save(dash.frames, OUT / "demo_v2_combined.mp4")
    if "disturbance" in a.only:
        sc = Scene()
        seed = 990200
        scfg = sample_scene(seed, "standard", make_reach_check(sc))
        agent = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
        agent.perturb = {}
        dash, s = run(agent, scfg, "V.I.S.O.R. v2: cube pushed mid-grasp")
        k = agent.perturb.get("at_ctrl_step")
        frames = dash.frames
        if k is not None:
            i = k // dash.every
            banner(frames[i:i + 40], "DISTURBANCE: cube pushed 4.5 cm while the gripper descends -> surprise -> replan",
                   (60, 80, 255))
        summary["disturbance"] = dict(seed=seed, success=s["success"], cubes=s["cubes_correct"],
                                      surprises=s["surprises"], perturb=agent.perturb)
        save(frames, OUT / "demo_v2_disturbance.mp4")
    if "mock_hw" in a.only:
        from scripts.run_real import ShadowBackend
        from visor.hw.calibrate import load_camera
        from visor.hw.factory import make_mock_backend
        from visor.hw.mock_world import Gaps
        cam = load_camera(Path("calib/mock")) or "calibrate"
        be = make_mock_backend(Gaps.random(np.random.default_rng(0), 1.0), seed=0, with_depth=False, cam_params=cam)
        base = json.loads(Path("calib/mock/base_pose.json").read_text())["base"]
        seed = 990300
        scfg = sample_scene(seed, "standard", make_reach_check(be.world.scene))
        c2 = dict(cfg, planner=dict(cfg["planner"], max_plan_steps=10))
        sb = ShadowBackend(be)
        shadow = VisorAgent(sb, c2, wm, mode="full", seed=seed)
        shadow.base_override = base
        d1, s1 = run(shadow, scfg, "V.I.S.O.R. v2 on Mock hardware: SHADOW")
        banner(d1.frames, "SHADOW: real camera + encoders; planned commands go only to the twin (arm holds)")
        agent = VisorAgent(be, cfg, wm, mode="full", seed=seed)
        d2, s2 = run(agent, scfg, "V.I.S.O.R. v2 on Mock hardware: REAL PATH")
        banner(d2.frames, "REAL PATH: every command through RealSafety (Mock arm with hidden sim-to-real gaps)",
               (80, 220, 120))
        summary["mock_hw"] = dict(seed=seed, shadow_commands=sb.n_cmds, success=s2["success"], cubes=s2["cubes_correct"],
                                  time_s=round(s2["sim_time_s"], 1))
        save(d1.frames + d2.frames, OUT / "demo_v2_mock_hw.mp4")
    old = json.loads((OUT / "demo_v2_summary.json").read_text()) if (OUT / "demo_v2_summary.json").exists() else {}
    summary = {**old, **summary}
    (OUT / "demo_v2_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
