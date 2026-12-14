"""Fixed low-level safety layer (allowed by the brief): joint limits, joint-speed cap,
fingertip height floor (except inside bins), workspace box, and a soft e-stop.

Every executed joint target passes through :meth:`SafetyFilter.filter`.
"""
from __future__ import annotations

import numpy as np

from visor.control.ik import IKSolver
from visor.control.primitives import TIP_BELOW_SITE



class SafetyFilter:
    def __init__(self, ik: IKSolver, dt: float = 0.05, max_joint_speed: float = 2.0, min_tip_z: float = 0.005,
                 workspace: dict | None = None, bin_half: float = 0.044, max_joint_accel: float | None = None):
        """``max_joint_accel`` (rad/s^2, v2): the same acceleration cap as the real safety layer, applied in every
        mode (data collection included) so the world model learns the motion the real arm actually performs."""
        self.ik = ik
        self.dt = dt
        self.vmax = max_joint_speed
        self.min_tip_z = min_tip_z
        self.ws = workspace or dict(xmin=-0.30, xmax=0.30, ymin=-0.42, ymax=0.05, zmax=0.55)
        from visor.robot_spec import SPEC
        jr = ik.m.jnt_range[ik.m.joint(SPEC.jaw_joint).id]
        self.lo = np.r_[ik.lo, jr[0]]
        self.hi = np.r_[ik.hi, jr[1]]
        self.bin_half = bin_half
        self.bins_xy: np.ndarray | None = None  # base frame, set by the planner from perception
        self.estop = False
        self.counts = {"clamped_limit": 0, "clamped_speed": 0, "estop": 0}
        self.amax = max_joint_accel
        self.v_prev = np.zeros(5)

    def set_bins(self, bins_xy: np.ndarray) -> None:
        self.bins_xy = np.asarray(bins_xy, float)

    def reset(self) -> None:
        self.estop = False
        self.counts = {"clamped_limit": 0, "clamped_speed": 0, "estop": 0}
        self.v_prev = np.zeros(5)

    def _inside_bin(self, xy: np.ndarray) -> bool:
        if self.bins_xy is None:
            return False
        return bool(np.any(np.all(np.abs(self.bins_xy - xy[None]) < self.bin_half, axis=1)))

    def check_pose(self, q: np.ndarray) -> str | None:
        """Return a violation name or None. Positions are in the robot base frame."""
        p, R = self.ik.fk(q[:5])
        tip = p - R[:, 1] * TIP_BELOW_SITE  # fingers point along -local y
        ws = self.ws
        floor = self.min_tip_z if not self._inside_bin(tip[:2]) else -0.002
        if tip[2] < floor - 1e-4:
            return "tip_below_floor"
        if not (ws["xmin"] <= p[0] <= ws["xmax"] and ws["ymin"] <= p[1] <= ws["ymax"] and p[2] <= ws["zmax"]):
            # the folded park pose sits above/behind the base: allow anything high above the base
            if not (np.hypot(p[0], p[1]) < 0.12 and p[2] > 0.15):
                return "outside_workspace"
        return None

    def filter(self, q_prev_cmd: np.ndarray, q_target: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Clamp a single control-step target. On a hard violation trigger the soft e-stop (hold)."""
        events = []
        q = np.asarray(q_target, float).copy()
        qc = np.clip(q, self.lo, self.hi)
        if np.any(np.abs(qc - q) > 1e-6):
            self.counts["clamped_limit"] += 1
            events.append("clamped_limit")
        q = qc
        step = self.vmax * self.dt
        dq = q[:5] - q_prev_cmd[:5]
        if np.any(np.abs(dq) > step + 1e-9):
            q[:5] = q_prev_cmd[:5] + np.clip(dq, -step, step)
            self.counts["clamped_speed"] += 1
            events.append("clamped_speed")
        if self.amax is not None:
            v_new = (q[:5] - q_prev_cmd[:5]) / self.dt
            dv = np.clip(v_new - self.v_prev, -self.amax * self.dt, self.amax * self.dt)
            q[:5] = q_prev_cmd[:5] + (self.v_prev + dv) * self.dt
            self.v_prev = self.v_prev + dv
        v = self.check_pose(q)
        if v is not None:
            self.estop = True
            self.counts["estop"] += 1
            events.append(f"estop:{v}")
            self.v_prev = np.zeros(5)
            return np.asarray(q_prev_cmd, float).copy(), events
        return q, events
