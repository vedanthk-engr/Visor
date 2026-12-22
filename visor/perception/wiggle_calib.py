"""Wiggle self-calibration: estimate the robot base pose from the camera.

The arm moves its wrist marker through ~6 known joint configurations (small
moves of base yaw, shoulder and elbow). For each one:
  * forward kinematics gives the marker position in the ROBOT BASE frame;
  * perception gives the marker position in the WORLD (camera) frame.
A 2-D rigid transform (x, y, yaw) + z offset is solved by least squares
(Kabsch/Umeyama in 2-D). No manual recalibration after base relocation.
"""
from __future__ import annotations

import math

import numpy as np

from visor.control.primitives import JAW_OPEN, ChunkBuilder
from visor.robot_spec import SPEC

MARKER_BODY = SPEC.marker_body
MARKER_LOCAL = np.array(SPEC.marker_local)


def kabsch_2d(B: np.ndarray, W: np.ndarray) -> tuple[float, float, float, float]:
    """Fit W ≈ R(yaw) B + t. Returns (tx, ty, yaw, rms residual)."""
    B = np.asarray(B, float)[:, :2]
    W = np.asarray(W, float)[:, :2]
    mb, mw = B.mean(0), W.mean(0)
    Bc, Wc = B - mb, W - mw
    H = Bc.T @ Wc
    yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    t = mw - R @ mb
    res = W - (B @ R.T + t)
    return float(t[0]), float(t[1]), yaw, float(np.sqrt((res ** 2).sum(1).mean()))


def wiggle_poses(ik) -> list[np.ndarray]:
    """6 joint configurations around a reference pose above the middle of the workspace."""
    ref, _, _ = ik.solve_robust(np.array([0.0, -0.19, 0.11]), 0.0, None)
    offs = [(0.35, 0.0, 0.0), (-0.35, 0.0, 0.0), (0.0, 0.15, 0.0), (0.0, -0.12, 0.12),
            (0.25, -0.1, -0.12), (-0.25, 0.12, 0.1)]
    poses = []
    for a, b, c in offs:
        q = ref.copy()
        q[0] += a
        q[1] += b
        q[2] += c
        poses.append(np.r_[np.clip(q, ik.lo, ik.hi), JAW_OPEN])
    return poses


def run_wiggle(scene, estimator, safety, builder: ChunkBuilder, settle_steps: int = 6, step_cb=None) -> dict:
    """Execute the wiggle on the (simulated) robot and solve for the base pose.

    ``step_cb(target)`` is called for each executed control step (for logging/data).
    """
    ik = builder.ik
    B, W = [], []
    for q_goal in wiggle_poses(ik):
        for _ in range(4):  # a few chunks to get there
            chunk = builder.build(scene.joints(), [(q_goal, 8)])
            for t in chunk[:8]:
                safe, _ = safety.filter(scene.ctrl, t)
                scene.step(safe)
                if step_cb:
                    step_cb(safe)
            if np.max(np.abs(scene.joints()[:5] - q_goal[:5])) < 0.01:
                break
        for _ in range(settle_steps):
            scene.step(scene.ctrl)
            if step_cb:
                step_cb(scene.ctrl)
        rgb, depth = scene.observe_camera()
        mb = ik.fk_point(scene.joints()[:5], MARKER_BODY, MARKER_LOCAL)  # base frame, from proprioception
        if depth is None:   # RGB-only camera: locate the marker on the plane at its FK height (base sits on the table)
            mw = estimator.detect_marker(rgb, None, z_hint=float(mb[2]))
        else:
            mw = estimator.detect_marker(rgb, depth)
        if mw is None:
            continue
        B.append(mb)
        W.append(mw)
    if len(B) < 3:
        return dict(ok=False, n=len(B))
    span = float(np.ptp(np.array(B)[:, :2], axis=0).max())
    if span < 0.04:      # v5: the arm hardly moved (held by the safety layer?): yaw is undetermined, never trust that fit
        return dict(ok=False, n=len(B), span_m=round(span, 4), reason="the arm did not move during the wiggle")
    tx, ty, yaw, rms = kabsch_2d(np.array(B), np.array(W))
    dz = float(np.mean(np.array(W)[:, 2] - np.array(B)[:, 2]))
    return dict(ok=True, base=[tx, ty, yaw], dz=dz, rms=rms, n=len(B))
