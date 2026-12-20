"""Stage 8 — disturbance robustness suite (where a world model should beat scripts).

Each disturbance is applied to the *simulated world* only; the agent sees it only through its camera and joints.
Disturbances are triggered by world-state conditions (not by agent internals), so every mode experiences the same
event at the equivalent moment:

* ``push_mid_grasp``   — the cube under a descending open gripper is pushed 3-5 cm.
* ``knock_carry``      — a carried cube is knocked out of the gripper onto the table (5-8 cm sideways).
* ``bin_moved``        — after the first cube is sorted (or 400 control steps), the bin of an unsorted cube slides 4 cm.
* ``cube_on_rim``      — at the start, one cube rests across the rim of a non-matching bin.
* ``cubes_touching``   — at the start, two cubes touch face to face.
* ``wrong_bin``        — at the start, one cube sits inside a wrong bin (must be picked out and re-sorted).
* ``lighting_change``  — after 250 control steps the key light dims to 45 % with a warm tint.
* ``occlusion``        — after 200 control steps a "hand" sweeps over the table for 3 s.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from visor.sim.scene import CUBE_HALF

TYPES = ("push_mid_grasp", "knock_carry", "bin_moved", "cube_on_rim", "cubes_touching", "wrong_bin",
         "lighting_change", "occlusion")
# v4: scenes in which the view from the gripper matters (validation 965000+, test 999000+)
#   rim               a cube lies across the wall of any bin, its own included
#   near_edge         a cube stands 1-4 mm from the outside of a bin wall
#   corner_wrong_bin  a cube sits in the corner of a wrong bin
#   cubes_touching    two cubes touch face to face
#   hand_over         a hand stays over the cubes for 8 s (the overhead camera sees nothing there)
#   misaligned        the encoders read 0.6-1.5 degrees wrong per joint: the fingers are not where the arm believes
WRIST_TYPES = ("rim", "near_edge", "corner_wrong_bin", "cubes_touching", "hand_over", "misaligned")
BIN_HALF, TABLE_LIM = 0.044, (0.30, 0.22)


class Disturber:
    def __init__(self, kind: str, seed: int):
        assert kind in TYPES + WRIST_TYPES, kind
        self.kind = kind
        self.rng = np.random.default_rng(seed + 4242)
        self.done = False
        self.t = 0
        self.info: dict = dict(kind=kind, applied=False)
        self._hand_t0 = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _set_cube(sc, i: int, xyz, yaw: float | None = None) -> None:
        a = sc.cube_qadr[i]
        sc.d.qpos[a:a + 3] = xyz
        if yaw is not None:
            sc.d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        sc.d.qvel[sc.cube_dadr[i]:sc.cube_dadr[i] + 6] = 0
        mujoco.mj_forward(sc.m, sc.d)

    def _free_xy(self, sc, p, exclude: int) -> bool:
        if abs(p[0]) > TABLE_LIM[0] or abs(p[1]) > TABLE_LIM[1]:
            return False
        for j, b in enumerate(sc.bin_xy()):
            if np.all(np.abs(p - b) < BIN_HALF + CUBE_HALF + 0.01):
                return False
        for k, c in enumerate(sc.cube_pos()):
            if k != exclude and np.linalg.norm(p - c[:2]) < 2 * CUBE_HALF * 1.5:
                return False
        base = np.asarray(sc.cfg.base[:2])
        return 0.10 < np.linalg.norm(p - base) < 0.30   # stays in reach

    def _free_xy_ignoring(self, sc, p, i: int, k: int) -> bool:
        """Free position next to cube ``i`` (which it is meant to touch) for cube ``k``."""
        if abs(p[0]) > TABLE_LIM[0] or abs(p[1]) > TABLE_LIM[1]:
            return False
        if any(np.all(np.abs(p - b) < BIN_HALF + CUBE_HALF + 0.01) for b in sc.bin_xy()):
            return False
        others = [c for j, c in enumerate(sc.cube_pos()) if j not in (i, k)]
        if any(np.linalg.norm(p - c[:2]) < 3 * CUBE_HALF for c in others):
            return False
        return 0.10 < np.linalg.norm(p - np.asarray(sc.cfg.base[:2])) < 0.30

    def _settle(self, sc, n: int = 150) -> None:
        for _ in range(n):
            mujoco.mj_step(sc.m, sc.d)

    # ------------------------------------------------------------------ hooks
    def on_reset(self, sc) -> None:
        """Initial-state disturbances (applied after the scene reset, before the agent first looks)."""
        cp, bins = sc.cube_pos(), sc.bin_xy()
        if self.kind == "wrong_bin":
            i = int(self.rng.integers(3))
            j = int((i + 1 + self.rng.integers(2)) % 3)
            self._set_cube(sc, i, [bins[j][0], bins[j][1], 0.002 + CUBE_HALF + 0.001], self.rng.uniform(0, 1.5))
            self._settle(sc)
            self.info.update(applied=True, cube=i, bin=j)
        elif self.kind == "cube_on_rim":
            i = int(self.rng.integers(3))
            j = int((i + 1 + self.rng.integers(2)) % 3)
            # straddle the wall that faces the table centre: half on the rim, leaning
            side = -1.0 if bins[j][1] > 0 else 1.0
            xy = [bins[j][0], bins[j][1] + side * (BIN_HALF - 0.002)]
            self._set_cube(sc, i, [xy[0], xy[1], 0.030 + CUBE_HALF + 0.001], 0.0)
            self._settle(sc, 300)
            self.info.update(applied=True, cube=i, bin=j, settled=sc.cube_pos()[i].round(4).tolist())
        elif self.kind == "cubes_touching":
            yaws = sc.cube_yaw()
            for i, k in self.rng.permutation([(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)]):
                yaw = float(yaws[i])
                for ang in yaw + np.array([0, 0.5, 1.0, 1.5]) * math.pi:   # face-to-face along the cube axes
                    p = cp[i, :2] + (2 * CUBE_HALF + 0.0008) * np.array([math.cos(ang), math.sin(ang)])
                    if self._free_xy(sc, p, exclude=int(k)) or self._free_xy_ignoring(sc, p, int(i), int(k)):
                        self._set_cube(sc, int(k), [p[0], p[1], CUBE_HALF + 0.0005], yaw)
                        self._settle(sc)
                        self.info.update(applied=True, cubes=[int(i), int(k)])
                        break
                if self.info["applied"]:
                    break
        elif self.kind == "rim":
            i, j = int(self.rng.integers(3)), int(self.rng.integers(3))
            to_base = np.asarray(sc.cfg.base[:2]) - bins[j]
            for a, s in self.rng.permutation([(0, 1), (0, -1), (1, 1), (1, -1)]):
                if s * to_base[a] < -0.10:                        # not the wall farthest from the arm
                    continue
                xy = bins[j].copy()
                xy[a] += s * (BIN_HALF - 0.002)
                xy[1 - a] += self.rng.uniform(-0.02, 0.02)
                self._set_cube(sc, i, [xy[0], xy[1], 0.030 + CUBE_HALF + 0.001], float(self.rng.uniform(-0.3, 0.3)))
                self._settle(sc, 300)
                break
            self.info.update(applied=True, cube=i, bin=j, settled=sc.cube_pos()[i].round(4).tolist())
        elif self.kind == "near_edge":
            for _ in range(60):
                i, j = int(self.rng.integers(3)), int(self.rng.integers(3))
                a, s = int(self.rng.integers(2)), int(self.rng.choice([-1, 1]))
                xy = bins[j].copy()
                xy[a] += s * (BIN_HALF + CUBE_HALF + self.rng.uniform(0.001, 0.004))
                xy[1 - a] += self.rng.uniform(-0.025, 0.025)
                far = all(np.any(np.abs(xy - b) > BIN_HALF + CUBE_HALF + 0.012) for k, b in enumerate(bins) if k != j)
                if far and all(np.linalg.norm(xy - c[:2]) > 0.045 for k, c in enumerate(cp) if k != i) \
                        and 0.12 < np.linalg.norm(xy - np.asarray(sc.cfg.base[:2])) < 0.29 and abs(xy[0]) < 0.28 and xy[1] > -0.12:
                    self._set_cube(sc, i, [xy[0], xy[1], CUBE_HALF + 0.0005], 0.0)
                    self._settle(sc)
                    self.info.update(applied=True, cube=i, bin=j)
                    break
        elif self.kind == "corner_wrong_bin":
            i = int(self.rng.integers(3))
            j = int((i + 1 + self.rng.integers(2)) % 3)
            s = self.rng.choice([-1, 1], 2)
            off = 0.040 - CUBE_HALF - 0.0015
            self._set_cube(sc, i, [bins[j][0] + s[0] * off, bins[j][1] + s[1] * off, 0.002 + CUBE_HALF + 0.001], 0.0)
            self._settle(sc)
            self.info.update(applied=True, cube=i, bin=j)
        elif self.kind == "misaligned":
            e = np.radians(self.rng.uniform(0.6, 1.5, 5)) * self.rng.choice([-1, 1], 5)
            sc.q_offset = np.r_[e, 0.0]
            self.info.update(applied=True, offset_deg=np.degrees(e).round(2).tolist())
        self.done = self.info["applied"] or self.kind in ("cube_on_rim", "cubes_touching", "wrong_bin", "near_edge")

    def on_step(self, sc) -> None:
        """Called after every control step."""
        self.t += 1
        if self.kind == "occlusion" and self._hand_t0 is not None:
            self._move_hand(sc)
        if self.kind == "hand_over" and self._hand_t0 is not None:
            mid = sc.m.body("dist_hand").mocapid[0]
            if self.t - self._hand_t0 > 160:
                sc.d.mocap_pos[mid] = [-0.6, 0, -1]
                self._hand_t0 = None
            else:
                sc.d.mocap_pos[mid] = [*self._spot, 0.30]
        if self.done:
            return
        g = sc.grasp_pos()
        cp = sc.cube_pos()
        held = sc.held()
        if self.kind == "push_mid_grasp":
            d = np.linalg.norm(cp[:, :2] - g[:2], axis=1)
            i = int(np.argmin(d))
            if d[i] < 0.015 and g[2] < 0.05 and not held[i] and sc.ctrl[5] > 0.3 and not sc.sorted_mask()[i]:
                for _ in range(30):
                    ang = self.rng.uniform(0, 2 * math.pi)
                    p = cp[i, :2] + self.rng.uniform(0.03, 0.05) * np.array([math.cos(ang), math.sin(ang)])
                    if self._free_xy(sc, p, i):
                        self._set_cube(sc, i, [p[0], p[1], CUBE_HALF + 0.0005])
                        self.info.update(applied=True, cube=i, at=self.t)
                        self.done = True
                        break
        elif self.kind == "knock_carry":
            if held.any() and g[2] > 0.05:
                i = int(np.flatnonzero(held)[0])
                for _ in range(30):
                    ang = self.rng.uniform(0, 2 * math.pi)
                    p = g[:2] + self.rng.uniform(0.05, 0.08) * np.array([math.cos(ang), math.sin(ang)])
                    if self._free_xy(sc, p, i):
                        for w in sc.weld_ids:
                            sc.d.eq_active[w] = 0
                        self._set_cube(sc, i, [p[0], p[1], CUBE_HALF + 0.0005])
                        self._knocked = (i, p)
                        self.info.update(applied=True, cube=i, at=self.t)
                        self.done = True
                        break
        elif self.kind == "bin_moved":
            if sc.sorted_mask().any() or self.t >= 400:
                bins = sc.bin_xy()
                uns = [j for j in range(3) if not sc.sorted_mask()[j] and not held[j]]
                for j in self.rng.permutation(uns):
                    for _ in range(20):
                        ang = self.rng.uniform(0, 2 * math.pi)
                        nb = bins[j] + 0.04 * np.array([math.cos(ang), math.sin(ang)])
                        others = [bins[k] for k in range(3) if k != j]
                        if all(np.any(np.abs(nb - o) > 2 * BIN_HALF + 0.01) for o in others) and \
                                abs(nb[0]) < TABLE_LIM[0] and abs(nb[1]) < TABLE_LIM[1] and \
                                all(np.any(np.abs(c[:2] - nb) > BIN_HALF + CUBE_HALF) for c in sc.cube_pos()) and \
                                np.linalg.norm(nb - np.asarray(sc.cfg.base[:2])) < 0.30:
                            sc.m.body_pos[sc.bin_bids[j]] = [nb[0], nb[1], 0.0]
                            mujoco.mj_forward(sc.m, sc.d)
                            self.info.update(applied=True, bin=int(j), at=self.t, shift=0.04)
                            self.done = True
                            break
                    if self.done:
                        break
                if not self.done and self.t > 1200:
                    self.done = True
        elif self.kind == "lighting_change":
            if self.t >= 250:
                m = sc.m
                m.light_diffuse[sc.key_light] *= 0.45 * np.array([1.0, 0.85, 0.65])
                m.light_diffuse[sc.fill_light] *= 0.6
                self.info.update(applied=True, at=self.t)
                self.done = True
        elif self.kind == "hand_over":
            if self.t >= 150:
                left = np.flatnonzero(~sc.sorted_mask() & ~held)
                if len(left):
                    self._spot = cp[left[np.argmin(np.linalg.norm(cp[left][:, :2] - g[:2], axis=1))], :2].copy()
                    self._hand_t0 = self.t
                    self.info.update(applied=True, at=self.t)
                self.done = True
        elif self.kind == "occlusion":
            if self.t >= 200:
                self._hand_t0 = self.t
                self.info.update(applied=True, at=self.t)
                self.done = True

    def _move_hand(self, sc) -> None:
        mid = sc.m.body("dist_hand").mocapid[0]
        u = (self.t - self._hand_t0) / 60.0          # 3 s at 20 Hz
        if u > 1.0:
            sc.d.mocap_pos[mid] = [-0.6, 0, -1]
            self._hand_t0 = None
            return
        y0 = float(np.mean(sc.cube_pos()[:, 1]))
        sc.d.mocap_pos[mid] = [-0.35 + 0.7 * u, y0, 0.22]

    def restore(self, sc) -> None:
        """Undo model-level changes (bin pose, lights) so the next episode starts from the nominal model."""
        if self.kind == "misaligned":
            sc.q_offset = np.zeros(6)
        mid = sc.m.body("dist_hand").mocapid[0]
        sc.d.mocap_pos[mid] = [-0.6, 0, -1]
