"""What the wrist camera changes in the plan (overhead_wrist only).

1. fusion         every cube's position is the inverse-variance mean of both cameras; contradictions are rejected; a cube
                  hidden from above is kept up to date from the wrist.
2. refinement     in the last centimetres the same estimate re-centres every candidate on the offset measured at the gripper.
3. release gate   a chunk that opens the gripper over a bin must put the cube inside; otherwise it is re-centred.
4. verification   "held" needs the touch sense and the wrist picture to agree; otherwise the cube is grasped again.

Positions are in the base frame as forward kinematics sees it, i.e. the frame the arm is commanded in: an arm that stands
4 mm beside where it believes to be sees the cube 4 mm displaced, which is exactly the correction the grasp needs.
"""
from __future__ import annotations

import math
import time

import numpy as np

from visor.perception.state_estimator import CUBE_HALF
from visor.perception.wrist_estimator import LANDING, WristEstimator, landing
from visor.robot_spec import SPEC

NEAR_Z, NEAR_XY = 0.060, 0.045       # "final approach": gripper below this height and this close to a cube


class WristFusion:
    """Per-episode state of the wrist branch. ``switches``: fusion, refine, release_gate, verify_grasp."""

    def __init__(self, mount: dict, ik, switches: dict | None = None, sys_sigma: float = 0.0015, latency: float = 0.0, net=None):
        s = switches or {}
        self.on = {k: bool(s.get(k, True)) for k in ("fusion", "refine", "release_gate", "verify_grasp")}
        self.est = WristEstimator(mount, ik, net)
        self.ik = ik
        self.sys = sys_sigma             # m: error of base calibration + arm, not visible in the overhead picture
        self.latency = latency           # s: age of the picture relative to the encoders (real hardware)
        self.last = None                 # WristObs of the latest picture
        self.bin_shift = np.zeros((3, 2))    # wrist-measured minus overhead bin position, kept between looks
        self.bin_w = np.zeros(3)
        self.no_count = 0
        self.notes: list[str] = []       # why the last decision differs from what the overhead camera alone says
        self.log: list[dict] = []        # events of the last look

    # ------------------------------------------------------------------ perception
    def look(self, obs, rgb, jaw_cmd: float, speed: float = 0.0, sigma=None):
        """Refine ``obs`` in place with one wrist picture; returns the :class:`WristObs`."""
        self.notes, self.log = [], []
        t0 = time.perf_counter()
        h = int(np.flatnonzero(obs.held)[0]) if obs.held.any() else -1
        blocked = jaw_cmd < 0.0 and obs.joints[5] > SPEC.jaw_blocked
        W = self.est.look(rgb, obs.joints, obs.bin_xy, obs.cube_pos, obs.cube_yaw, bin_yaw=float(obs.extra.get("bin_yaw", 0.0)),
                          jaw_cmd=jaw_cmd if blocked else 1.0, held=h)
        W.ms = 1000 * (time.perf_counter() - t0)
        self.last = W
        extra = speed * self.latency
        g = self.est.g
        if self.on["verify_grasp"]:
            self._verify(obs, W, h, blocked)
        so = np.asarray(sigma if sigma is not None else np.full(3, 0.002), float)
        age = np.asarray(obs.extra.get("age", np.zeros(3)))
        fused_sigma = np.hypot(so, self.sys)
        falling = np.zeros(3, bool)
        used, shift, before = np.zeros(3, bool), np.zeros(3), np.array(obs.cube_pos, float)
        for i in range(3):
            if obs.held[i] or not W.visible[i]:
                continue
            if W.held[i] > 0.8 and g[2] > 0.045:          # still between the opening fingers or falling: not on the table yet
                obs.cube_pos[i], obs.cube_visible[i], obs.in_bin[i] = W.pos[i], True, False
                fused_sigma[i] = 0.004
                falling[i] = any(np.abs(W.pos[i][:2] - b).max() < 0.040 for b in obs.bin_xy)
                continue
            near = g[2] < NEAR_Z and float(np.linalg.norm(W.pos[i][:2] - g[:2])) < NEAR_XY
            if not self.on["refine" if near else "fusion"]:
                continue
            sw = W.sigma[i] + extra
            fresh = bool(obs.cube_visible[i])
            s0 = float(np.hypot(so[i], self.sys)) if fresh else float(np.hypot(so[i] + 0.002 * min(age[i], 10), self.sys))
            d = float(np.linalg.norm(W.pos[i][:2] - obs.cube_pos[i][:2]))
            if fresh and d > max(0.010, 4 * math.hypot(s0, sw)):
                self.log.append(dict(kind="wrist_reject", cube=i, mm=round(1000 * d, 1)))
                continue                                  # the two cameras disagree: one of them looks at something else
            if not fresh and d > 0.02 and sw > 0.004:
                continue
            w = s0 ** 2 / (s0 ** 2 + sw ** 2) if fresh or d < 3 * s0 else 1.0
            new = obs.cube_pos[i].copy()
            new[:2] += w * (W.pos[i][:2] - new[:2])
            if not fresh:
                new[2] = W.pos[i][2]
                obs.cube_yaw[i] = W.yaw[i]
                obs.cube_visible[i] = True
                obs.in_bin[i] = [bool(np.all(np.abs(new[:2] - b) < 0.032)) and new[2] < 0.03 for b in obs.bin_xy]
                self.notes.append(f"cube{i} hidden from above, seen by the wrist camera")
                self.log.append(dict(kind="wrist_fill", cube=i, mm=round(1000 * d, 1)))
            elif near and w * d > 0.0015:
                self.notes.append(f"wrist camera re-centred cube{i} by {1000 * w * d:.1f} mm")
            shift[i] = 1000 * w * d
            obs.cube_pos[i] = new
            fused_sigma[i] = 1 / math.sqrt(1 / s0 ** 2 + 1 / sw ** 2)
            used[i] = True
        if self.on["fusion"]:
            for j in range(3):
                if np.isfinite(W.bin_xy[j]).all() and W.bin_sigma[j] < 0.004:
                    d = W.bin_xy[j] - obs.bin_xy[j]
                    if np.linalg.norm(d) > 0.015:
                        continue
                    sw = W.bin_sigma[j] * 1.5 + extra + 0.0005
                    w = self.sys ** 2 / (self.sys ** 2 + sw ** 2)
                    self.bin_shift[j] += 0.6 * (w * d - self.bin_shift[j]) if self.bin_w[j] else w * d
                    self.bin_w[j] = 1.0
            obs.bin_xy = obs.bin_xy + self.bin_shift
        obs.extra["falling"] = falling
        obs.extra["wrist"] = dict(visible=W.visible.copy(), offset=np.nan_to_num(W.offset), held=W.held.copy(), sigma=fused_sigma,
                                  used=used, shift_mm=shift.round(2), rim=W.rim, clear_mm=W.clear_mm, target=W.target, overhead=before)
        return W

    def _verify(self, obs, W, h: int, blocked: bool) -> None:
        """Touch and picture must agree on what is between the fingers."""
        seen = int(np.argmax(W.held))
        p = float(W.held[seen])
        if h >= 0:
            if W.held[h] >= 0.35:
                self.no_count = 0
            elif p > 0.6:                                 # something is held, but another colour
                obs.held[:] = False
                obs.held[seen] = True
                obs.cube_pos[seen] = W.extra.get("held_pos", obs.cube_pos[h])
                self.notes.append(f"wrist camera sees cube{seen} in the gripper, not cube{h}")
                self.log.append(dict(kind="grasp_check", touch=h, wrist=seen, verdict="other cube"))
            else:
                self.no_count += 1
                if self.no_count >= 2:                    # two pictures without any cube between the fingers
                    obs.held[:] = False
                    self.notes.append("jaw is blocked but the wrist camera sees no cube: grasp again")
                    self.log.append(dict(kind="grasp_check", touch=h, wrist=-1, verdict="empty"))
        else:
            self.no_count = 0
            if blocked and p > 0.75:                      # the touch sense called it a wall, the picture shows the cube
                obs.held[seen] = True
                obs.cube_pos[seen] = self.est.g - np.array([0, 0, 0.0075])
                obs.in_bin[seen] = False
                self.notes.append(f"wrist camera confirms cube{seen} in the gripper")
                self.log.append(dict(kind="grasp_check", touch=-1, wrist=seen, verdict="held"))

    # ------------------------------------------------------------------ release gate
    def opening(self, c, q0) -> np.ndarray | None:
        """Joint angles at which a chunk starts to open the gripper (None: it does not)."""
        j = np.asarray(c.chunk)[:, 5]
        prev = np.r_[q0[5], j[:-1]]
        k = np.flatnonzero((j - prev > 0.02) & (np.arange(len(j)) < 10))
        return None if not len(k) else (np.asarray(q0, float) if k[0] == 0 else np.asarray(c.chunk)[k[0] - 1])

    def gate(self, c, obs, q0) -> dict | None:
        """Verdict on a candidate that lets go of the held cube; None if it does not."""
        if not obs.held.any():
            return None
        q = self.opening(c, q0)
        if q is None:
            return None
        h = int(np.flatnonzero(obs.held)[0])
        p, R = self.ik.fk(q[:5])
        g0, R0 = self.ik.fk(np.asarray(obs.joints)[:5])
        yaw = math.atan2(R[1, 0], R[0, 0])
        off, seen = np.zeros(2), False
        W = self.last
        if W is not None and W.visible[h]:               # where the cube really sits between the fingers
            o = W.offset[h]
            up = np.array([-R[1, 0], R[0, 0]])
            off = np.asarray(R[:2, 0]) * o[0] + up / max(1e-6, np.linalg.norm(up)) * o[1]
            seen = True
        xy = np.asarray(p[:2]) + off
        a = float(obs.extra.get("bin_yaw", 0.0))
        M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        v, clear, j = landing(xy @ M, yaw - a, np.asarray(obs.bin_xy) @ M, 0.0015)
        return dict(verdict=LANDING[v], clear_mm=round(1000 * clear, 1), bin=j, cube=h, off=off, seen=seen)
