"""Render the images used by README.md into docs/images/ (tracked by git; outputs/ is not).

  python scripts/make_readme_images.py

* copies the report figures from results/plots/
* renders the simulated SO-ARM100 in every test condition from several camera angles (validation-range seeds,
  never test seeds)
* records an action sequence of the world-model planner (wiggle -> reach -> descend -> grasp -> carry -> place)
* shows what perception sees (noisy RGB, depth, detections)
* grabs frames + a short GIF from the demo videos
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import yaml

from visor.control.primitives import PARK_Q
from visor.sim.randomize import CONDITIONS, sample_scene
from visor.sim.scene import Scene, make_reach_check

OUT = Path("docs/images")
SEED0 = 871000  # validation-range seeds (test seeds start at 900000)


def label(img, text, scale=0.8):
    img = np.ascontiguousarray(img.copy())
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (w + 16, h + 16), (20, 20, 20), -1)
    cv2.putText(img, text, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def free_cam(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


VIEWS = {  # name -> camera (named model camera or free camera)
    "overhead (robot's camera)": "overhead",
    "front": "demo",
    "oblique left": free_cam([0.0, -0.05, 0.05], 0.85, -135, -32),
    "oblique right": free_cam([0.0, -0.05, 0.05], 0.85, -45, -32),
    "side": free_cam([0.0, 0.0, 0.08], 0.85, 180, -12),
    "behind the arm": free_cam([0.0, -0.10, 0.05], 0.75, 90, -38),
}


def render(sc, cam, w=640, h=480):
    r = sc._renderer(h, w, False)
    r.update_scene(sc.d, camera=cam)
    return r.render()


def pose_arm(sc, q):
    sc.d.qpos[:6] = q
    sc.ctrl = np.asarray(q, float).copy()
    sc.d.ctrl[:] = q
    mujoco.mj_forward(sc.m, sc.d)


def conditions_gallery(sc, rc):
    """Every condition x several angles, arm hovering over the workspace."""
    work = np.r_[sc.ik.solve_robust(np.array([0.0, -0.19, 0.09]), 0.0, None)[0], 0.42]
    sheet_rows = []
    for k, cond in enumerate(CONDITIONS):
        scfg = sample_scene(SEED0 + k, cond, rc)
        sc.reset(scfg)
        pose_arm(sc, work)
        tiles = [label(render(sc, cam), f"{cond}: {name}", 0.6) for name, cam in VIEWS.items()]
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
        imageio.imwrite(OUT / f"condition_{cond}.png", grid)
        sheet_rows.append(np.concatenate([label(cv2.resize(render(sc, "overhead"), (400, 300)), cond, 0.6),
                                          cv2.resize(render(sc, VIEWS["oblique left"]), (400, 300))], 1))
        print("condition", cond, "ok", flush=True)
    imageio.imwrite(OUT / "conditions_overview.png",
                    np.concatenate([np.concatenate(sheet_rows[i:i + 2], 1) for i in range(0, 6, 2)], 0))


def perception_view(sc, rc):
    from visor.perception.state_estimator import StateEstimator
    from visor.sim.randomize import NOMINAL_BASE

    scfg = sample_scene(SEED0 + 20, "combined", rc)
    sc.reset(scfg)
    pose_arm(sc, PARK_Q)
    est = StateEstimator(sc.camera_params(), NOMINAL_BASE)
    rgb, depth = sc.observe_camera()
    est.detect_bins(rgb, depth)
    q = sc.joints()
    obs = est.observe(rgb, depth, q, sc.ctrl[5], sc.ik.fk(q[:5])[0])
    dz = np.clip(est.backproject(depth)[..., 2] / 0.10, 0, 1)  # height above the table, 0-10 cm
    dimg = cv2.applyColorMap((255 * dz).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    det = rgb.copy()
    names = ["red", "green", "blue"]
    for i in range(3):
        if obs.cube_visible[i]:
            pw = est.base_to_world(obs.cube_pos[i])
            u, v = est.project(pw).astype(int)
            cv2.circle(det, (u, v), 14, (255, 255, 255), 2)
            cv2.putText(det, f"{names[i]} cube", (u + 16, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if est.bins_world is not None:
            u, v = est.project(np.r_[est.bins_world[i], 0.0]).astype(int)
            cv2.rectangle(det, (u - 40, v - 40), (u + 40, v + 40), (255, 255, 0), 2)
            cv2.putText(det, f"{names[i]} bin", (u - 38, v - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    imageio.imwrite(OUT / "perception.png", np.concatenate([label(rgb, "noisy RGB", 0.6), label(dimg, "depth -> height above table (0-10 cm)", 0.6),
                                                            label(det, "detected cubes + bins", 0.6)], 1))
    print("perception ok", flush=True)


def action_sequence(sc, rc):
    """Run the frozen world-model planner and keep one frame per new phase, from two angles + wrist camera."""
    from visor.models.ensemble import WorldModelEnsemble
    from visor.planning.mpc import VisorAgent

    cfg = yaml.safe_load(open("config.yaml"))
    ck = "checkpoints/frozen/visor_wm.pt" if Path("checkpoints/frozen/visor_wm.pt").exists() else "checkpoints/default.pt"
    wm = WorldModelEnsemble.load(ck)
    scfg = sample_scene(SEED0 + 30, "standard", rc)
    agent = VisorAgent(sc, cfg, wm, mode="full", seed=SEED0 + 30)
    frames, seen = [], set()

    def snap(title):
        g = sc.grasp_pos()
        close = free_cam([g[0], g[1], max(0.03, g[2] * 0.6)], 0.42, -125, -28)
        a = label(render(sc, close), title, 0.7)
        b = label(render(sc, "overhead"), "overhead", 0.6)
        c = label(cv2.resize(render(sc, "wrist_cam", 320, 240), (640, 480)), "wrist camera", 0.6)
        frames.append((title, np.concatenate([a, b, c], 1)))

    def on_plan(ag, rec):
        k = rec.chosen.kind
        key = (k, rec.chosen.cube) if k in ("grasp", "place") else k
        if k in ("reach", "descend", "grasp", "carry", "place", "release") and key not in seen and len(frames) < 9:
            seen.add(key)
            snap(f"step {rec.step}: {rec.chosen.describe()}")

    calib = {"n": 0}

    def wiggle_cb(ag):
        calib["n"] += 1
        if calib["n"] == 30:
            snap("wiggle self-calibration")

    agent.on_control_step = wiggle_cb
    agent.on_plan = on_plan
    s = agent.run_episode(scfg)
    snap(f"done: {s['cubes_correct']}/3 sorted")
    for k, (t, f) in enumerate(frames):
        imageio.imwrite(OUT / f"sequence_{k:02d}.png", f)
    print("sequence", [t for t, _ in frames], "success", s["success"], flush=True)
    return [t for t, _ in frames], s


def video_frames():
    for name in ("dashboard", "surprise"):
        p = Path(f"outputs/demo_{name}.mp4")
        if not p.exists():
            continue
        rd = imageio.get_reader(str(p))
        n = rd.count_frames()
        picks = [int(n * f) for f in (0.3, 0.55, 0.8)]
        for j, i in enumerate(picks):
            imageio.imwrite(OUT / f"demo_{name}_{j}.png", rd.get_data(i))
        gif = [cv2.resize(rd.get_data(i), (512, 288), interpolation=cv2.INTER_AREA) for i in range(0, n, 4)]
        imageio.mimsave(OUT / f"demo_{name}.gif", gif, duration=0.25, loop=0)
        rd.close()
        print("video", name, n, "frames", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in Path("results/plots").glob("*.png"):
        shutil.copy(p, OUT / p.name)
    for c in CONDITIONS:
        g = Path(f"outputs/scenes/_grid_{c}.png")
        if g.exists():
            shutil.copy(g, OUT / f"grid_{c}.png")
    sc = Scene()
    rc = make_reach_check(sc)
    conditions_gallery(sc, rc)
    perception_view(sc, rc)
    action_sequence(sc, rc)
    video_frames()


if __name__ == "__main__":
    main()
