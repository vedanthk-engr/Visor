"""Finale scene generator: seeded trial scenes that are mechanically reachable and visually solvable on the
*calibrated* geometry of the rig (simulated nominal rig, the Mock rig in calib/mock, or the real rig in calib/).

A scene is the v4 sampler's scene (:func:`visor.sim.randomize.sample_scene`, same seed -> same scene as the sim test)
moved rigidly from the nominal robot base onto the measured one, and accepted only if

* **reachable**: every grasp / hover / place / carry pose is IK-solvable top-down (``make_reach_check``) for the base
  the trial uses (for base relocation: the *new* base);
* **visible**: every cube top-face corner and bin rim corner projects into the calibrated overhead picture with a
  margin, is not hidden by the parked arm, and objects are separated in the picture;
* **detectable** (optional, ``render_check``): the twin renders the scene through the calibrated camera and the robot's
  own RGB perception finds all three cubes and bins within 15 mm. Lighting and surface conditions are therefore
  never harder than the perception can see by construction.

If a sampled scene fails, the next sample is drawn from the same scene seed (the sampler's retry loop), so a trial's
scene depends only on (seed, condition, geometry).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from visor.sim.randomize import NOMINAL_BASE, SceneConfig, sample_scene

CUBE = 0.025
BIN_OUTER = 0.088
MARGIN_PX = 12          # visible: every outline corner at least this far inside the picture
MIN_SEP_PX = 8           # visible: object outlines at least this far apart in the picture (~5 mm)
DETECT_TOL = 0.015      # detectable: perceived positions within 15 mm of the target


# ---------------------------------------------------------------------- geometry
@dataclass
class Geometry:
    """Calibrated geometry the scenes are generated for: overhead camera + measured robot base (world frame)."""
    cam: dict
    base: tuple = NOMINAL_BASE
    source: str = "sim nominal"

    @staticmethod
    def nominal(scene=None) -> "Geometry":
        from visor.sim.scene import Scene
        sc = scene or Scene()
        return Geometry(cam=sc.camera_params(), base=tuple(NOMINAL_BASE), source="sim nominal")

    @staticmethod
    def from_calib(calib_dir: str | Path) -> "Geometry":
        """Camera from ``<calib_dir>/camera*.json`` and base from ``base_pose.json`` (wiggle calibration)."""
        from visor.hw.calibrate import load_camera
        d = Path(calib_dir)
        cam = load_camera(d)
        if cam is None:
            raise FileNotFoundError(f"no camera calibration in {d} (scripts/hw_calibrate.py intrinsics/table)")
        bp = d / "base_pose.json"
        base = tuple(json.loads(bp.read_text())["base"]) if bp.exists() else tuple(NOMINAL_BASE)
        return Geometry(cam=cam, base=tuple(float(v) for v in base),
                        source=f"{d.as_posix()} ({'measured base' if bp.exists() else 'nominal base: no base_pose.json'})")

    def to_dict(self) -> dict:
        cam = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.cam.items()}
        return dict(cam=cam, base=list(self.base), source=self.source)


def _rigid(base_from, base_to):
    """World->world map that carries a layout made for ``base_from`` onto ``base_to`` (same base-frame coordinates)."""
    fx, fy, fyaw = base_from
    tx, ty, tyaw = base_to
    d = tyaw - fyaw
    c, s = math.cos(d), math.sin(d)

    def f(p):
        x, y = p[0] - fx, p[1] - fy
        return [tx + c * x - s * y, ty + s * x + c * y]
    return f, d


def move_scene(cfg: SceneConfig, base: tuple) -> SceneConfig:
    """``cfg`` (made for the nominal base) moved rigidly so the robot's base is the measured ``base``; a base
    relocation offset in ``cfg.base`` is kept relative to the measured base."""
    out = SceneConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    if tuple(base) == tuple(NOMINAL_BASE):
        return out                                   # nominal rig: exactly the sim test's scene
    f, d = _rigid(NOMINAL_BASE, base)
    out.cube_xy = [[round(v, 5) for v in f(p)] for p in cfg.cube_xy]
    out.bin_xy = [[round(v, 5) for v in f(p)] for p in cfg.bin_xy]
    out.cube_yaw = [round(y + d, 5) for y in cfg.cube_yaw]
    bx, by = f(cfg.base[:2])
    out.base = [round(bx, 5), round(by, 5), round(cfg.base[2] + d, 5)]
    return out


# ---------------------------------------------------------------------- checks
def _square(c, half, yaw=0.0, z=0.0) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    pts = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return np.array([[c[0] + cy * x - sy * y, c[1] + sy * x + cy * y, z] for x, y in pts])


def outlines(cfg: SceneConfig) -> dict:
    """World-frame outlines: cube top faces (z = cube edge) and bin rims (z = 3 cm)."""
    return dict(cubes=[_square(cfg.cube_xy[i], CUBE / 2, cfg.cube_yaw[i], CUBE) for i in range(3)],
                bins=[_square(cfg.bin_xy[j], BIN_OUTER / 2, 0.0, 0.03) for j in range(3)])   # bins: world-aligned


def _project(cam: dict, pw: np.ndarray) -> np.ndarray:
    from visor.hw.calibrate import project
    return project(cam, pw)


def visibility(cfg: SceneConfig, geom: Geometry, arm=None) -> dict:
    """Is every object fully inside the calibrated picture, unhidden by the parked arm and separated from the rest?"""
    cam = geom.cam
    w, h = int(cam["w"]), int(cam["h"])
    ol = outlines(cfg)
    polys = [_project(cam, p) for p in ol["cubes"] + ol["bins"]]
    margin = min(float(min(p[:, 0].min(), p[:, 1].min(), w - p[:, 0].max(), h - p[:, 1].max())) for p in polys)
    hidden = []
    if arm is not None:
        for i in range(3):
            if arm.hidden(np.array([*cfg.cube_xy[i], CUBE])):
                hidden.append(f"cube {i}")
    # separation between cube outlines and from other cubes / bins (true distance between the projected polygons)
    def gap(a, b):
        import cv2
        pa, pb = a.astype(np.float32).reshape(-1, 1, 2), b.astype(np.float32).reshape(-1, 1, 2)
        if any(cv2.pointPolygonTest(pb, (float(x), float(y)), False) >= 0 for x, y in a) or \
                any(cv2.pointPolygonTest(pa, (float(x), float(y)), False) >= 0 for x, y in b):
            return 0.0
        # convex polygons: the closest pair always involves a vertex of one of them
        return float(min(min(abs(cv2.pointPolygonTest(pb, (float(x), float(y)), True)) for x, y in a),
                         min(abs(cv2.pointPolygonTest(pa, (float(x), float(y)), True)) for x, y in b)))
    sep = min([gap(polys[i], polys[k]) for i in range(3) for k in range(i + 1, 3)] +
              [gap(polys[i], polys[3 + j]) for i in range(3) for j in range(3)])
    ok = margin >= MARGIN_PX and not hidden and sep >= MIN_SEP_PX
    return dict(ok=bool(ok), margin_px=round(margin, 1), min_sep_px=round(sep, 1), hidden=hidden)


class Checker:
    """Reachability + visibility (+ optional twin-render detection) for one geometry; reuses one sim scene."""

    def __init__(self, geom: Geometry, render_check: bool = False, scene=None):
        from visor.sim.scene import Scene, make_reach_check
        self.geom = geom
        self.sc = scene or Scene()
        self.reach = make_reach_check(self.sc)
        self.render_check = render_check
        self.last: dict = {}
        self.camera_down = False          # real gripper whose camera hangs down: objects stay away from the base

    def _arm(self, cfg):
        try:
            from visor.control.primitives import PARK_Q
            from visor.perception.rgb_estimator import RGBEstimator
            est = RGBEstimator(self.geom.cam, tuple(cfg.base), ik=self.sc.ik)
            est.update_arm(PARK_Q)
            return est
        except Exception:                                    # pragma: no cover - arm mask is an extra check
            return None

    def detect(self, cfg: SceneConfig) -> dict:
        """Render the scene in the twin (arm parked); does the robot's RGB perception find everything?

        Rendered and perceived through the twin's own camera: this tests *visual* solvability (lighting, surface,
        occlusion, colour contrast). Fit to the calibrated camera is the separate projection check (``visibility``)."""
        import mujoco
        from visor.control.primitives import PARK_Q
        from visor.perception.rgb_estimator import RGBEstimator
        sc = self.sc
        sc.reset(cfg)
        sc.d.qpos[:6] = PARK_Q                          # the robot looks with the arm parked (as at episode start)
        mujoco.mj_forward(sc.m, sc.d)
        rgb = sc.observe_camera()[0]
        est = RGBEstimator(sc.camera_params(), tuple(cfg.base), ik=sc.ik)
        bins = est.detect_bins(rgb, None)
        ok_c = est.seed_cubes(rgb, None)
        cube_err = [float(np.linalg.norm(est.last_cube_world[i][:2] - np.array(cfg.cube_xy[i]))) if ok_c[i] else None
                    for i in range(3)]
        bin_err = ([float(np.linalg.norm(bins[j][:2] - np.array(cfg.bin_xy[j]))) for j in range(3)]
                   if bins is not None else [None] * 3)
        good = all(e is not None and e < DETECT_TOL for e in cube_err + bin_err)
        return dict(ok=bool(good), cube_err_mm=[None if e is None else round(1000 * e, 1) for e in cube_err],
                    bin_err_mm=[None if e is None else round(1000 * e, 1) for e in bin_err])

    def __call__(self, cfg_nominal: SceneConfig) -> bool:
        cfg = move_scene(cfg_nominal, self.geom.base)
        r = dict(reachable=bool(self.reach(cfg)))
        if self.camera_down:
            from visor.hw.camera_guard import reach_ok
            r["reachable"] = r["reachable"] and reach_ok(cfg)
        if r["reachable"]:
            r["visible"] = visibility(cfg, self.geom, self._arm(cfg))
            if r["visible"]["ok"] and self.render_check:
                r["detectable"] = self.detect(cfg)
        r["ok"] = r["reachable"] and r.get("visible", {}).get("ok", False) and \
            (not self.render_check or r.get("detectable", {}).get("ok", False))
        self.last = r
        return r["ok"]


# ---------------------------------------------------------------------- trial scenes
@dataclass
class TrialScene:
    trial_id: str
    block: str
    condition: str
    seed: int
    cfg: dict                     # world-frame SceneConfig on the calibrated geometry
    base_before: list             # where the base is when the operator lays out the scene
    base_after: list              # where the base must be for the run (differs only for base relocation)
    instruction: str
    checks: dict = field(default_factory=dict)
    geometry: str = ""

    def scene_config(self) -> SceneConfig:
        return SceneConfig.from_dict(self.cfg)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "TrialScene":
        return TrialScene(**d)


def generate(trial, checker: Checker) -> TrialScene:
    """The checked scene of one :class:`visor.finale.protocol.Trial` on ``checker``'s geometry."""
    from visor.finale.protocol import INSTRUCTIONS
    if checker.camera_down:
        from visor.hw.camera_guard import MIN_CUBE_REACH
        scene = sample_scene(trial.seed, trial.condition, checker, max_tries=400, cube_r_min=MIN_CUBE_REACH)
    else:
        scene = sample_scene(trial.seed, trial.condition, checker)
    cfg = move_scene(scene, checker.geom.base)
    checks = dict(checker.last)
    if checker.render_check and "detectable" not in checks:
        checks["detectable"] = checker.detect(cfg)
    moved = trial.condition in ("base_relocation", "combined")
    ins = INSTRUCTIONS[trial.condition]
    if moved:
        dx, dy = (np.array(cfg.base[:2]) - np.array(checker.geom.base[:2])) * 1000
        dyaw = math.degrees(cfg.base[2] - checker.geom.base[2])
        ins += f" Move the base {dx:+.0f} mm x, {dy:+.0f} mm y, rotate {dyaw:+.1f} deg (outline B on the sheet)."
    return TrialScene(trial_id=trial.trial_id, block=trial.block, condition=trial.condition, seed=trial.seed,
                      cfg=cfg.to_dict(), base_before=list(checker.geom.base), base_after=list(cfg.base),
                      instruction=ins, checks=checks, geometry=checker.geom.source)


def generate_all(trials, geom: Geometry, render_check: bool = False, camera_down: bool = False) -> list[TrialScene]:
    ck = Checker(geom, render_check=render_check)
    ck.camera_down = camera_down
    try:
        return [generate(t, ck) for t in trials]
    finally:
        ck.sc.close()
