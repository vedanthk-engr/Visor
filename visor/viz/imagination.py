"""Imagination view: the predicted futures of the top candidates, drawn in the camera image
(OpenCV, headless) and in the interactive MuJoCo viewer (``viewer.user_scn``)."""
from __future__ import annotations

import cv2
import mujoco
import numpy as np

from visor.data.dataset import CUBE_DIM, ROBOT_DIM

CUBE_BGR = [(40, 40, 230), (40, 200, 40), (230, 90, 30)]


def score_color(t: float) -> tuple[int, int, int]:
    """t in [0,1]: 0 = red (low score) -> 1 = green (high score). Returns RGB 0-255."""
    t = float(np.clip(t, 0, 1))
    return int(255 * (1 - t)), int(60 + 195 * t), 40


def candidate_futures(agent, rec) -> list[dict]:
    """World-frame predicted gripper path (from the chunk via FK) and predicted cube positions at +16."""
    if not rec.top:
        return []
    est = agent.est
    ik = agent.sc.ik
    scores = np.array([t[1] for t in rec.top])
    lo, hi = scores.min(), scores.max()
    out = []
    for rank, (c, s, pred16, pred8) in enumerate(rec.top):
        path_b = np.array([ik.fk(q[:5])[0] for q in c.chunk[::2]])
        path_w = est.base_to_world(path_b)
        cubes_b = pred16[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, :3]
        out.append(dict(rank=rank, score=s, t=(s - lo) / (hi - lo + 1e-9), chosen=(c is rec.chosen) or rank == 0,
                        label=c.describe(), path=path_w, cubes=est.base_to_world(cubes_b),
                        held=pred16[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)[:, 3]))
    return out


def draw_overlay(img: np.ndarray, futures: list[dict], est, scale: float = 1.0) -> np.ndarray:
    """Draw predicted trajectories (score-coloured; chosen = white, thick) on an overhead RGB image."""
    out = img.copy()
    for f in sorted(futures, key=lambda f: -f["rank"]):  # best drawn last (on top)
        uv = est.project(f["path"]) * scale
        col = (255, 255, 255) if f["chosen"] else score_color(f["t"])
        th = 3 if f["chosen"] else 1
        pts = uv.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, col, th, cv2.LINE_AA)
        cv2.circle(out, tuple(pts[-1, 0]), 4 if f["chosen"] else 2, col, -1, cv2.LINE_AA)
        for i, cw in enumerate(f["cubes"]):
            p = (est.project(cw) * scale).astype(int)
            cv2.circle(out, tuple(p), 9 if f["chosen"] else 6, col if not f["chosen"] else (255, 255, 255), 1, cv2.LINE_AA)
    return out


def add_viewer_geoms(scn: mujoco.MjvScene, futures: list[dict], max_geom_left: int = 300) -> None:
    """Interactive viewer: small spheres along each predicted gripper path, capsule for the chosen one."""
    scn.ngeom = 0
    for f in futures:
        rgb = np.array(score_color(f["t"])) / 255.0
        rgba = np.r_[(1, 1, 1) if f["chosen"] else rgb, 0.9 if f["chosen"] else 0.6]
        size = 0.006 if f["chosen"] else 0.0035
        pts = f["path"]
        for k in range(len(pts)):
            if scn.ngeom >= scn.maxgeom - 1 or max_geom_left <= 0:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), pts[k], np.eye(3).flatten(),
                                rgba.astype(np.float32))
            scn.ngeom += 1
            max_geom_left -= 1
        if f["chosen"]:
            for cw in f["cubes"]:
                if scn.ngeom >= scn.maxgeom - 1:
                    return
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([0.0135, 0.0135, 0.0135]), cw,
                                    np.eye(3).flatten(), np.array([1, 1, 1, 0.25], np.float32))
                scn.ngeom += 1
