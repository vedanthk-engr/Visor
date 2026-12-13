"""Damped-least-squares inverse kinematics for the SO-ARM100 gripper site.

The arm has 5 arm DoF (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll) + jaw.
We solve for a full top-down gripper pose: position of ``grasp_site`` plus an
orientation whose finger axis points straight down and whose jaw-closing axis
has a requested yaw. 5 DoF is exactly enough for this (the arm plane is set
by the base rotation, the wrist roll sets the yaw).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
N_ARM = 5
HOME_Q = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.0])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def target_rotation(yaw: float) -> np.ndarray:
    """Rotation matrix (world <- site) for a top-down gripper with jaw axis at ``yaw``.

    Site local x = jaw closing axis (horizontal, yaw), local y = up (fingers point -y = down).
    """
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, 1.0])
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


class IKSolver:
    """DLS IK on a private MjData so it never disturbs the simulation state."""

    def __init__(self, model: mujoco.MjModel, site: str = "grasp_site"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.lo = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 0].copy()
        self.hi = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 1].copy()
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------
    def fk(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Site position and rotation (world frame) for arm joints ``q5``."""
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def fk_point(self, q5: np.ndarray, body: str, local: np.ndarray) -> np.ndarray:
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ local

    def natural_yaw(self, target_xy: np.ndarray) -> float:
        """Jaw yaw that keeps the wrist roll near its neutral value (perpendicular to the arm)."""
        mujoco.mj_kinematics(self.m, self.d)
        base = self.d.xpos[self.m.body("Base").id]
        v = target_xy - base[:2]
        return math.atan2(v[1], v[0]) + math.pi / 2  # perpendicular to the radial direction

    def best_yaw(self, target_xy: np.ndarray, cube_yaw: float) -> float:
        """Among the 4 symmetric grasp yaws of a cube, pick the one closest to the natural yaw."""
        nat = self.natural_yaw(target_xy)
        k = round(wrap(nat - cube_yaw) / (math.pi / 2))
        return wrap(cube_yaw + k * math.pi / 2)

    def solve(
        self,
        pos: np.ndarray,
        yaw: float,
        q_init: np.ndarray | None = None,
        iters: int = 60,
        tol: float = 1e-3,
        rot_weight: float = 0.15,
        damping: float = 0.02,
    ) -> tuple[np.ndarray, float]:
        """Return (q5, position error in m). The orientation is weighted lower than position."""
        q = (HOME_Q[:N_ARM] if q_init is None else np.asarray(q_init, float)[:N_ARM]).copy()
        Rt = target_rotation(yaw)
        err_p = 1.0
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            er = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
            err_p = float(np.linalg.norm(ep))
            if err_p < tol and np.linalg.norm(er) < 0.02:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, self.dadr], rot_weight * self.jacr[:, self.dadr]])
            e = np.concatenate([ep, rot_weight * er])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.5:
                dq *= 0.5 / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, _ = self.fk(q)
        return q, float(np.linalg.norm(pos - p))

    def tilt(self, q5: np.ndarray) -> float:
        """Angle (rad) between the finger axis and straight down."""
        _, R = self.fk(q5)
        return float(math.acos(np.clip(R[2, 1], -1, 1)))

    _SEEDS = [HOME_Q[:5], np.array([0.0, -2.5, 2.5, 1.2, -1.57]), np.array([0.0, -1.0, 1.0, 1.5, -1.57])]

    def solve_robust(self, pos: np.ndarray, yaw: float, q_init: np.ndarray | None = None,
                     allow_tilt: bool = True, tol: float = 0.003) -> tuple[np.ndarray, float, bool]:
        """Top-down IK with multi-start; if infeasible and ``allow_tilt``, fall back to position priority.

        Returns (q5, position error, top_down_ok).
        """
        best = None
        inits = ([] if q_init is None else [np.asarray(q_init)[:5]]) + self._SEEDS
        for k, init in enumerate(inits):
            init = init.copy()
            if k > 0 or q_init is None:  # aim the base rotation at the target
                v = pos[:2] - self.d.xpos[self.m.body("Base").id][:2]
                mujoco.mj_kinematics(self.m, self.d)
                base_yaw = math.atan2(self.d.xmat[self.m.body("Base").id].reshape(3, 3)[1, 0],
                                      self.d.xmat[self.m.body("Base").id].reshape(3, 3)[0, 0])
                init[0] = wrap(math.atan2(v[1], v[0]) + math.pi / 2 - base_yaw)
            q, e = self.solve(pos, yaw, init)
            ok = e < tol and self.tilt(q) < 0.12
            if ok:
                return q, e, True
            if best is None or e < best[1]:
                best = (q, e)
        if allow_tilt:
            q, e = self.solve(pos, yaw, best[0], iters=80, rot_weight=0.02)
            if e < best[1]:
                best = (q, e)
        return best[0], best[1], False
