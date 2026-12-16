"""Motion primitives -> joint-position target chunks at 20 Hz.

All Cartesian targets are in the ROBOT BASE frame (z = height above the table).
A primitive is turned into a list of joint-space waypoints; ``ChunkBuilder``
time-parameterizes them with a joint-speed cap and smoothstep profiles and
returns the first ``H`` control steps as an (H, 6) array (5 arm joints + jaw).
Anything beyond H steps is simply re-planned at the next planning step.
"""
from __future__ import annotations

import math

import numpy as np

from visor.control.ik import IKSolver
from visor.robot_spec import SPEC

JAW_OPEN = SPEC.jaw_open
JAW_CLOSED = SPEC.jaw_closed
JAW_IN_BIN = 0.30                     # widest opening whose finger footprint (+-33 mm) fits inside a bin (+-40 mm)
PARK_Q = np.r_[SPEC.park_q[:5], JAW_OPEN]

GRASP_Z = 0.020   # grasp-site height when grasping a cube on the table (fingertips ~5 mm above table)
HOVER_Z = 0.065   # hover above a cube before descending
CARRY_Z = 0.075   # carrying height (cube bottom clears 3 cm bin walls)
PLACE_Z = SPEC.place_z   # release height above a bin (SO-ARM100 0.055, SO-101 0.065)
TIP_BELOW_SITE = SPEC.tip_below_site  # fingertip is this far below grasp_site when top-down


_T1 = 0.7
_PEAK = 1.0 / (_T1 + 0.5 * (1 - _T1))  # peak/average speed ratio of the profile


def _profile(t: float) -> float:
    """Constant velocity, then a quadratic ease-out over the last 30 %.

    Starting at cruise speed matters: chunks are re-planned every 8 steps, so an
    ease-in profile would keep the arm permanently in its slow acceleration phase.
    """
    if t < _T1:
        return _PEAK * t
    u = t - _T1
    return _PEAK * (_T1 + u - u * u / (2 * (1 - _T1)))


def jaw_state(q_jaw: float) -> float:
    """Snap a jaw angle to a command: a jaw blocked by a cube (or shut) stays CLOSED; an open jaw keeps its opening
    (v3: a partly open jaw inside a bin must not open into the walls while lifting)."""
    return JAW_CLOSED if q_jaw < SPEC.jaw_snap else min(float(q_jaw), JAW_OPEN)


class ChunkBuilder:
    def __init__(self, ik: IKSolver, H: int = 16, dt: float = 0.05, vmax: float = 1.6, jaw_steps: int = 5):
        self.ik = ik
        self.H = H
        self.dt = dt
        self.vmax = vmax
        self.jaw_steps = jaw_steps

    # ---------------------------------------------------------------- helpers
    def site_pos(self, q: np.ndarray) -> np.ndarray:
        p, _ = self.ik.fk(np.asarray(q)[:5])
        return p

    def pose(self, pos, yaw, q_init) -> np.ndarray:
        q5, _, _ = self.ik.solve_robust(np.asarray(pos, float), float(yaw), q_init, allow_tilt=True)
        return q5

    def build(self, q0: np.ndarray, waypoints: list[tuple[np.ndarray, int]], speed: float = 1.0) -> np.ndarray:
        """``waypoints``: list of (q6 goal, minimum steps). Returns (H, 6) targets."""
        out = []
        q = np.asarray(q0, float).copy()
        vstep = self.vmax * self.dt * max(0.2, speed)
        for goal, min_steps in waypoints:
            goal = np.asarray(goal, float)
            arm_disp = np.max(np.abs(goal[:5] - q[:5]))
            n = max(int(min_steps), int(math.ceil(arm_disp / vstep * _PEAK)))
            if abs(goal[5] - q[5]) > 0.05:
                n = max(n, self.jaw_steps)
            for k in range(1, n + 1):
                s = _profile(k / n)
                out.append(q + s * (goal - q))
                if len(out) >= self.H:
                    return np.array(out[: self.H])
            q = goal
        while len(out) < self.H:
            out.append(q.copy())
        return np.array(out[: self.H])

    # ---------------------------------------------------------------- primitives
    def _lift_first(self, q0: np.ndarray, z_min: float, jaw: float) -> list:
        """If the gripper is low, first rise vertically to ``z_min`` (avoids dragging along the table)."""
        p = self.site_pos(q0)
        if p[2] < z_min - 0.012:
            _, R = self.ik.fk(q0[:5])
            yaw = math.atan2(R[1, 0], R[0, 0])
            q_up = self.pose([p[0], p[1], z_min], yaw, q0[:5])
            return [(np.r_[q_up, jaw], 4)]
        return []

    def approach(self, q0, target_xy, yaw, dz=0.0, dxy=(0.0, 0.0), speed=1.0, jaw=JAW_OPEN):
        """Move to hover above a cube with the gripper open."""
        wps = self._lift_first(q0, HOVER_Z, jaw_state(q0[5]))
        tgt = [target_xy[0] + dxy[0], target_xy[1] + dxy[1], HOVER_Z + dz]
        q_init = wps[-1][0][:5] if wps else q0[:5]
        wps.append((np.r_[self.pose(tgt, yaw, q_init), jaw], 6))
        return self.build(q0, wps, speed)

    def descend(self, q0, target_xy, yaw, dz=0.0, dxy=(0.0, 0.0), speed=0.7, jaw=JAW_OPEN):
        tgt = [target_xy[0] + dxy[0], target_xy[1] + dxy[1], GRASP_Z + dz]
        return self.build(q0, [(np.r_[self.pose(tgt, yaw, q0[:5]), jaw], 8)], speed)

    def close_gripper(self, q0, q_hold=None):
        qh = q0[:5] if q_hold is None else q_hold[:5]
        return self.build(q0, [(np.r_[qh, JAW_CLOSED], 6)])

    def open_gripper(self, q0, jaw: float = JAW_OPEN):
        return self.build(q0, [(np.r_[q0[:5], jaw], 6)])

    def lift(self, q0, z=CARRY_Z, speed=1.0):
        p = self.site_pos(q0)
        _, R = self.ik.fk(q0[:5])
        yaw = math.atan2(R[1, 0], R[0, 0])
        return self.build(q0, [(np.r_[self.pose([p[0], p[1], z], yaw, q0[:5]), jaw_state(q0[5])], 8)], speed)

    def carry_to(self, q0, bin_xy, dxy=(0.0, 0.0), dz=0.0, speed=1.0):
        """Carry (gripper keeps its state) to above a bin at carrying height."""
        jaw = jaw_state(q0[5])
        wps = self._lift_first(q0, CARRY_Z + dz, jaw)
        tgt = [bin_xy[0] + dxy[0], bin_xy[1] + dxy[1], CARRY_Z + dz]
        yaw = self.ik.natural_yaw(np.asarray(tgt[:2]))
        q_init = wps[-1][0][:5] if wps else q0[:5]
        wps.append((np.r_[self.pose(tgt, yaw, q_init), jaw], 8))
        return self.build(q0, wps, speed)

    def place(self, q0, bin_xy, dxy=(0.0, 0.0), dz=0.0, speed=1.0):
        """Lower over a bin and open the gripper."""
        tgt = [bin_xy[0] + dxy[0], bin_xy[1] + dxy[1], PLACE_Z + dz]
        yaw = self.ik.natural_yaw(np.asarray(tgt[:2]))
        q_low = self.pose(tgt, yaw, q0[:5])
        return self.build(q0, [(np.r_[q_low, jaw_state(q0[5])], 2), (np.r_[q_low, JAW_OPEN], 5)], speed)

    def retreat(self, q0, dz=0.05, speed=1.0):
        p = self.site_pos(q0)
        _, R = self.ik.fk(q0[:5])
        yaw = math.atan2(R[1, 0], R[0, 0])
        z = min(p[2] + dz, CARRY_Z + 0.01)
        return self.build(q0, [(np.r_[self.pose([p[0], p[1], z], yaw, q0[:5]), JAW_OPEN], 6)], speed)

    def home(self, q0, speed=1.0):
        return self.build(q0, [(PARK_Q.copy(), 10)], speed)

    def goto(self, q0, pos, yaw, jaw, speed=1.0, min_steps=8):
        return self.build(q0, [(np.r_[self.pose(pos, yaw, q0[:5]), jaw], min_steps)], speed)
