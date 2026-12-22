"""Simulation demo of the printed overhead-camera stand (assets/overhead_mount) with the SO-101 and VISOR v4.

    python scripts/demo_overhead_mount.py [--seed 990005] [--condition layout] [--no-baseline]
    python scripts/demo_overhead_mount.py --live      # watch it in a MuJoCo 3D window instead (no video, no baseline)

The arm stands on the official arm_base, as on the real stand: 7.4 mm higher than in the v4 twin (``--flat`` keeps the
twin's height, for comparison). VISOR's base pose is x, y, yaw only, so this also tests that height difference.

Builds a separate copy of the v4 scene with the stand in it (nothing of Mission Control or the v4 assets is changed),
runs one VISOR episode, records an outside view next to the overhead camera's picture, and checks for anomalies:

* clearance between the arm and the stand at every control step, and any contact
* whether any part of the stand appears in the overhead picture VISOR uses
* the stand's shadow on the work area
* the same scene without the stand (episode result and collisions), for comparison

Outputs: outputs/overhead_mount_demo/{demo.mp4, report.json, still_*.png, scene_with_stand.xml}
The stand's parts come from ``python scripts/make_overhead_mount.py`` (assets/overhead_mount/assembled/).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASM = ROOT / "assets" / "overhead_mount" / "assembled"
OUT = ROOT / "outputs" / "overhead_mount_demo"
SRC_XML = ROOT / "assets" / "visor_scene_so101_v4.xml"
ARM_XML = ROOT / "assets" / "so101" / "so101_visor_v4.xml"
STAND_RGBA = "0.16 0.16 0.18 1"
NO_BASE_MOVE = ("standard", "layout", "lighting", "surface")   # the stand is fixed to the arm base, which these keep in place


def p(path: Path) -> str:
    return path.resolve().as_posix()


def stand_xml(L: dict) -> tuple[str, str]:
    """(asset block, worldbody block): visual meshes (group 1) + invisible collision blocks (group 4)."""
    parts = L["parts"]
    assets = "\n".join(f'    <mesh name="stand_{n}" file="{p(ASM / (n + ".stl"))}" scale="0.001 0.001 0.001"/>' for n in parts)
    vis = "\n".join(f'    <geom name="stand_vis_{n}" type="mesh" mesh="stand_{n}" rgba="{STAND_RGBA}" group="1" '
                    f'contype="0" conaffinity="0"/>' for n in parts)
    mm = lambda v: np.asarray(v, float) / 1000.0                                                     # noqa: E731
    S, Sb = float(L["post_section"]) / 1000.0, float(L["boom_section"]) / 1000.0
    (px, py), (z0, z1) = mm(L["post_xy"]), mm(L["post_z"])
    boxes = [("post", (px, py, (z0 + z1) / 2), (S / 2, S / 2, (z1 - z0) / 2), 0.0)]
    (bx0, by0, bz0), (bx1, by1, bz1) = mm(L["bar"][0]), mm(L["bar"][1])
    boxes.append(("bar", ((bx0 + bx1) / 2, (by0 + by1) / 2, (bz0 + bz1) / 2), ((bx1 - bx0) / 2, (by1 - by0) / 2, (bz1 - bz0) / 2), 0.0))
    a, b = mm(L["boom_from"]), mm(L["boom_to"])
    zb0, zb1 = mm(L["boom_z"])
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    length = float(np.linalg.norm(b - a))
    boxes.append(("boom", ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (zb0 + zb1) / 2), (length / 2, Sb / 2, (zb1 - zb0) / 2), yaw))
    if "leg_y" in L:                                                      # straight part of the head, along -y at x = 0
        ly0, ly1 = mm(L["leg_y"])
        boxes.append(("leg", (b[0], (ly0 + ly1) / 2, (zb0 + zb1) / 2), (Sb / 2, (ly1 - ly0) / 2, (zb1 - zb0) / 2), 0.0))
    hx, hy, hz = mm(L["hinge"])
    boxes.append(("hinge", (hx, hy, (hz + zb0) / 2), (0.008, 0.004, (zb0 - hz) / 2 + 0.004), 0.0))
    lx, ly, lz = mm(L["lens"])
    cam_body = ((lx, ly, lz + 0.017), (0.050, 0.025, 0.015))          # stand-in for the webcam body (10 x 5 x 3 cm)
    col = []
    for n, c, h, yw in boxes:
        q = f'{math.cos(yw / 2):.6f} 0 0 {math.sin(yw / 2):.6f}'
        col.append(f'    <geom name="stand_col_{n}" type="box" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" size="{h[0]:.5f} {h[1]:.5f} {h[2]:.5f}" '
                   f'quat="{q}" group="4" rgba="1 0 0 0.3" contype="1" conaffinity="2"/>')
    (cx, cy, cz), (sx, sy, sz) = cam_body
    col.append(f'    <geom name="stand_vis_webcam" type="box" pos="{cx:.5f} {cy:.5f} {cz:.5f}" size="{sx} {sy} {sz}" rgba="0.08 0.08 0.08 1" '
               f'group="1" contype="0" conaffinity="0"/>')
    return assets, "    <!-- printed overhead-camera stand (assets/overhead_mount) -->\n" + vis + "\n" + "\n".join(col)


def build_scene(flat: bool = False) -> Path:
    L = yaml.safe_load((ASM / "layout.yaml").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    lift = 0.0 if flat else float(L["arm_lift"]) / 1000.0          # the arm seated on arm_base
    arm = ARM_XML.read_text(encoding="utf-8")
    for k, v in {'<body name="Base" pos="0 0.22 0">': f'<body name="Base" pos="0 0.22 {lift:.4f}">',
                 'meshdir="assets"': f'meshdir="{p(ROOT / "assets/so101/assets")}/"'}.items():
        assert arm.count(k) == 1, k
        arm = arm.replace(k, v)
    arm_path = OUT / "so101_on_arm_base.xml"
    arm_path.write_text(arm, encoding="utf-8")
    x = SRC_XML.read_text(encoding="utf-8")
    rep = {
        '<include file="so101/so101_visor_v4.xml"/>': f'<include file="{p(arm_path)}"/>',
        'meshdir="so101/assets/"': f'meshdir="{p(ROOT / "assets/so101/assets")}/"',
        'file="calib/': f'file="{p(ROOT / "assets/calib")}/',
    }
    for k, v in rep.items():
        assert k in x, k
        x = x.replace(k, v)
    lines = [ln for ln in x.splitlines() if 'name="camera_mast"' not in ln]   # the old placeholder mast: replaced by the stand
    x = "\n".join(lines)
    assets, world = stand_xml(L)
    x = x.replace("  </asset>", assets + "\n  </asset>", 1)
    i = x.rindex("</worldbody>")
    x = x[:i] + world + "\n  " + x[i:]
    path = OUT / "scene_with_stand.xml"
    path.write_text(x, encoding="utf-8")
    mujoco.MjModel.from_xml_path(str(path))      # fails here, before any episode, if the scene is broken
    return path


class Watch:
    """Per control step: clearance arm <-> stand, contacts; every other step a video frame."""

    def __init__(self, sc, out_mp4: Path | None, size=(1280, 720)):
        self.sc, m = sc, sc.m
        self.stand_col = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("stand_col_")]
        static = {m.body("Base").id, m.body("base").id}          # the arm's fixed base sits on arm_base, 1 mm from the bar
        self.arm = [g for g in range(m.ngeom) if sc.arm_geom[g] and m.geom_bodyid[g] not in static and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX,
                                                                                     mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)]
        self.min_d, self.min_where, self.contacts, self.k = 1.0, None, 0, 0
        self.trace = []
        self.size = size
        self.ffmpeg = None
        self.viewer = None
        if out_mp4 is not None:
            w, h = size
            self.r_out = mujoco.Renderer(m, h, w - 480)
            self.r_cam = mujoco.Renderer(m, 270, 480)
            self.cam = mujoco.MjvCamera()
            self.cam.lookat[:] = [-0.02, 0.12, 0.38]
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 1.75, -18.0, -125.0
            self.opt = mujoco.MjvOption()
            self.ffmpeg = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                            "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                                            str(out_mp4)], stdin=subprocess.PIPE)

    def clearance(self) -> tuple[float, str]:
        m, d = self.sc.m, self.sc.d
        best, where = 1.0, None
        ft = np.zeros(6)
        for s in self.stand_col:
            for g in self.arm:
                dist = mujoco.mj_geomDistance(m, d, g, s, 0.25, ft)
                if dist < best:
                    best, where = dist, f"{m.body(m.geom_bodyid[g]).name} <-> {m.geom(s).name[10:]}"
        return best, where

    def step(self, agent, label: str = "") -> None:
        sc = self.sc
        dist, where = self.clearance()
        self.trace.append(dist)
        if dist < self.min_d:
            self.min_d, self.min_where = dist, where
        for k in range(sc.d.ncon):
            c = sc.d.contact[k]
            if c.dist < 0.0 and (c.geom1 in self.stand_col or c.geom2 in self.stand_col):
                self.contacts += 1
        self.k += 1
        if self.ffmpeg is not None and self.k % 2 == 0:
            self.frame(dist, label)
        if self.viewer is not None:
            self.show(dist, label)

    def show(self, dist, label) -> None:
        """Live window: sync the viewer and pace the sim to real time."""
        v, d = self.viewer, self.sc.d
        if not v.is_running():
            raise SystemExit("[mount demo] viewer closed")
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     "sim time\nclearance to stand\nclosest so far\ncontacts with stand\n",
                     f"{d.time:5.1f} s\n{dist * 1000:5.0f} mm\n{self.min_d * 1000:5.0f} mm\n{self.contacts}\n{label}"))
        v.sync()
        if not hasattr(self, "t0"):
            self.t0 = (time.time(), d.time)
        ahead = (d.time - self.t0[1]) - (time.time() - self.t0[0])
        if ahead > 0:
            time.sleep(ahead)

    def frame(self, dist, label) -> None:
        sc, (w, h) = self.sc, self.size
        self.r_out.update_scene(sc.d, camera=self.cam, scene_option=self.opt)
        left = self.r_out.render()
        self.r_cam.update_scene(sc.d, camera="overhead")
        top = self.r_cam.render()
        right = np.full((h, 480, 3), 24, np.uint8)
        right[40:310] = top
        txt = [("Overhead camera (what VISOR sees)", 24), (f"sim time {sc.d.time:5.1f} s", 350),
               (f"arm <-> stand clearance {dist * 1000:5.0f} mm", 385), (f"closest so far {self.min_d * 1000:5.0f} mm", 420),
               (f"contacts with the stand: {self.contacts}", 455), (label, 500)]
        for t, y in txt:
            cv2.putText(right, t, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        img = np.concatenate([left, right], axis=1)
        cv2.putText(img, "VISOR v4 + printed overhead stand (simulation)", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        self.ffmpeg.stdin.write(np.ascontiguousarray(img).tobytes())
        self.last = img

    def close(self) -> None:
        if self.ffmpeg is not None:
            self.ffmpeg.stdin.close()
            self.ffmpeg.wait()


def overhead_checks(sc, out: Path) -> dict:
    """Stand pixels in the overhead picture (segmentation) and its shadow on the work area (with vs without the stand)."""
    m, d = sc.m, sc.d
    spec = sc.specs["overhead"]
    w, h = spec.w, spec.h
    stand_vis = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("stand_vis_")}
    r = mujoco.Renderer(m, h, w)
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="overhead")
    seg = r.render()
    r.disable_segmentation_rendering()
    obj, typ = seg[..., 0], seg[..., 1]
    in_view = int((np.isin(obj, list(stand_vis)) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))).sum())
    opt_on, opt_off = mujoco.MjvOption(), mujoco.MjvOption()
    opt_off.geomgroup[1] = 0
    r.update_scene(d, camera="overhead", scene_option=opt_on)
    with_stand = r.render().astype(np.int16)
    r.update_scene(d, camera="overhead", scene_option=opt_off)
    without = r.render().astype(np.int16)
    diff = np.abs(with_stand - without).max(axis=2)
    shadow = diff > 8
    cv2.imwrite(str(out / "still_overhead_with_stand.png"), with_stand.astype(np.uint8)[:, :, ::-1])
    cv2.imwrite(str(out / "still_overhead_shadow_mask.png"), (shadow * 255).astype(np.uint8))
    r.close()
    return dict(picture=[w, h], stand_pixels_in_picture=in_view, shadow_pixels=int(shadow.sum()),
                shadow_fraction=round(float(shadow.mean()), 4), max_brightness_change=int(diff.max()),
                mean_change_in_shadow=round(float(diff[shadow].mean()), 1) if shadow.any() else 0.0)


def run(scene_xml: Path | None, seed: int, condition: str, cfg: dict, record: bool, live: bool = False) -> dict:
    import visor.sim.scene as S
    from visor.control.primitives import PARK_Q
    from visor.modes import load_mode
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    S.SCENE_XML = scene_xml or SRC_XML
    sc = S.Scene()
    pack, cfg2, wm, fallback = load_mode(cfg)
    scfg = sample_scene(seed, condition, S.make_reach_check(sc))
    agent = VisorAgent(sc, cfg2, wm, mode="full", logger=None, seed=seed)
    agent.fallback = fallback
    watch = Watch(sc, OUT / "demo.mp4" if record else None) if scene_xml else None
    extra = {}
    if live:
        import mujoco.viewer
        watch.viewer = mujoco.viewer.launch_passive(sc.m, sc.d)
        with watch.viewer.lock():
            c = watch.viewer.cam
            c.lookat[:] = [-0.02, 0.12, 0.38]
            c.distance, c.elevation, c.azimuth = 1.75, -18.0, -125.0
    if watch:
        agent.on_control_step = lambda ag: watch.step(ag, f"{pack.mode}, scene {condition} #{seed}")
    t = time.time()
    s = agent.run_episode(scfg, episode_id=0)
    s["wall_s"] = round(time.time() - t, 1)
    if watch:
        extra["overhead"] = overhead_checks(sc, OUT)
        q0 = sc.joints().copy()                                     # finish by parking, as the arm does between runs
        for k in range(60):
            sc.step(q0 + (PARK_Q - q0) * min(1.0, (k + 1) / 40))
            watch.step(agent, "moving to the park pose")
        for k in range(20):
            watch.step(agent, "parked")
        if record:
            cv2.imwrite(str(OUT / "still_last_frame.png"), watch.last[:, :, ::-1])
        watch.close()
        if live:
            print("[mount demo] done; close the viewer window to exit", flush=True)
            while watch.viewer.is_running():
                watch.viewer.sync()
                time.sleep(0.05)
        extra["clearance"] = dict(min_mm=round(watch.min_d * 1000, 1), closest_pair=watch.min_where, contacts=watch.contacts,
                                  steps=len(watch.trace), park_pose_min_mm=round(min(watch.trace[-80:]) * 1000, 1))
    keep = ("success", "cubes_correct", "sim_time_s", "collisions", "surprises", "wall_s", "camera_mode", "decisions")
    res = {k: s[k] for k in keep if k in s}
    res["collision_events"] = int(sc.events.get("collision", 0)) if hasattr(sc, "events") else None
    res.update(extra)
    sc.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=990005)
    ap.add_argument("--condition", default="layout", choices=NO_BASE_MOVE)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--live", action="store_true", help="watch in a MuJoCo viewer window")
    ap.add_argument("--flat", action="store_true", help="arm at the twin's height instead of seated on arm_base")
    a = ap.parse_args()
    from visor.paths import load_config
    cfg = load_config("config.yaml")
    xml = build_scene(a.flat)
    print(f"[mount demo] scene: {xml}", flush=True)
    rep = dict(seed=a.seed, condition=a.condition, camera_mode=cfg.get("camera_mode"))
    if a.live:
        print("[mount demo] live:", json.dumps(run(xml, a.seed, a.condition, cfg, record=False, live=True), default=str), flush=True)
        return
    rep["with_stand"] = run(xml, a.seed, a.condition, cfg, record=True)
    print("[mount demo] with stand:", json.dumps(rep["with_stand"], default=str), flush=True)
    if not a.no_baseline:
        rep["without_stand"] = run(None, a.seed, a.condition, cfg, record=False)
        print("[mount demo] without stand:", json.dumps(rep["without_stand"], default=str), flush=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"[mount demo] wrote {OUT / 'demo.mp4'} and {OUT / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
