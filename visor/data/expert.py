"""Scripted expert (stand-in for leader-arm teleoperation demos).

The expert sees the ground-truth scene (as a human teleoperator would), picks
the nearest unsorted cube first, and acts through exactly the same primitive /
candidate family that the planner uses. It adds small random grasp offsets and
speed changes for diversity, injects failures in ~15-20 % of grasps
(offset grasp, early close, drop during carry) and then recovers by re-observing
and retrying. With a small probability it executes a random candidate
(exploration) so the world model also sees the consequences of "wrong" actions
(wrong bin, grasp in empty air, ...).
"""
from __future__ import annotations

import numpy as np

from visor.control.primitives import GRASP_Z, HOVER_Z, PLACE_Z
from visor.perception.state_estimator import Observation
from visor.planning.candidates import Candidate, CandidateGenerator


def gt_observation(scene) -> Observation:
    """Ground-truth state expressed like a perceived Observation (robot base frame)."""
    gt = scene.gt_state()
    cb = scene.world_to_base(gt["cube_pos"])
    bb = scene.world_to_base(np.c_[gt["bin_xy"], np.zeros(3)])[:, :2]
    return Observation(joints=gt["joints"], cube_pos=cb, cube_yaw=gt["cube_yaw"] - scene.cfg.base[2],
                       cube_visible=np.ones(3, bool), held=gt["held"], in_bin=gt["in_bin"], bin_xy=bb,
                       extra=dict(bin_yaw=-float(scene.cfg.base[2])))


class ScriptedExpert:
    def __init__(self, gen: CandidateGenerator, failure_rate: float = 0.18, explore_rate: float = 0.12,
                 rng: np.random.Generator | None = None):
        self.gen = gen
        self.failure_rate = failure_rate
        self.explore_rate = explore_rate
        self.recover_from_hover = False  # data-collection expert: False (as collected); scripted baseline: True
        self.rng = rng or np.random.default_rng(0)
        self.reset()

    def reset(self) -> None:
        self.target: int | None = None
        self.attempt_offset = np.zeros(2)
        self.failure: str | None = None
        self.attempt_open = False
        self.stats = {"grasp_attempts": 0, "injected": {"offset": 0, "early_close": 0, "drop": 0}, "explore": 0}
        self.repeat = 0
        self.last_kind = None
        self.attempts_on: dict[int, int] = {}
        self.blocked = 0                 # consecutive descends that did not reach their height
        self.force_flip = False

    def _new_attempt(self) -> None:
        self.attempt_open = True
        self.fresh = True
        self.stats["grasp_attempts"] += 1
        self.failure = None
        self.attempt_offset = np.clip(self.rng.normal(0, 0.002, 2), -0.004, 0.004)
        if self.rng.random() < self.failure_rate:
            self.failure = str(self.rng.choice(["offset", "early_close", "drop"], p=[0.45, 0.25, 0.30]))
            self.stats["injected"][self.failure] += 1
            if self.failure == "offset":
                ang = self.rng.uniform(0, 2 * np.pi)
                self.attempt_offset = self.rng.uniform(0.011, 0.018) * np.array([np.cos(ang), np.sin(ang)])

    def act(self, obs: Observation, q: np.ndarray, perc_obs: Observation | None = None,
            q_meas: np.ndarray | None = None) -> tuple[Candidate, str]:
        """Return (candidate with chunk, source label).

        ``q`` is the commanded joint vector (chunks start from it). ``q_meas`` (optional) are the measured joints: when
        given, the gating decisions (at the cube? low enough to grasp? over the bin?) use the MEASURED gripper pose, so
        the expert waits for a lagging arm instead of closing the jaw while it is still on its way (hardware path).
        """
        rng = self.rng
        if perc_obs is not None and rng.random() < self.explore_rate:
            templates = self.gen.proposals(perc_obs, q, rng)
            kind, cube, bin_ = templates[int(rng.integers(len(templates)))]
            c = Candidate(kind, cube, bin_, self.gen._sample_params(kind, rng))
            self.stats["explore"] += 1
            return self.gen.build(c, q, perc_obs), "explore"
        q_dec = q if q_meas is None else q_meas
        c, src = self._decide(obs, q_dec)
        if q_meas is not None and c.kind == "descend":
            # v3: the gripper was sent down but something stops it (finger on a wall or a cube): back off and take the
            # other grasp instead of pushing for the rest of the episode
            z_cmd, z = self.gen.b.site_pos(q)[2], self.gen.b.site_pos(q_meas)[2]
            self.blocked = self.blocked + 1 if z - z_cmd > 0.006 else 0
            if self.blocked >= 2:
                self.blocked, self.attempt_open = 0, False
                if self.target is not None:
                    self.attempts_on[self.target] = self.attempts_on.get(self.target, 0) + 1
                    self.force_flip = not self.force_flip
                return self.gen.build(Candidate("lift", -1, -1, dict(dz=0.01, speed=1.0)), q, obs), "blocked"
        if c.kind == self.last_kind:
            self.repeat += 1
        else:
            self.repeat = 0
        self.last_kind = c.kind
        if self.repeat > 8:  # stuck: back off and retry
            self.repeat = 0
            self.attempt_open = False
            c, src = Candidate("lift", -1, -1, dict(dx=0, dy=0, dz=0.01, speed=1.0)), "recover"
        return self.gen.build(c, q, obs), src

    def _decide(self, obs: Observation, q: np.ndarray) -> tuple[Candidate, str]:
        g = self.gen.b.site_pos(q)
        held = np.flatnonzero(obs.held)
        nominal = lambda: dict(dx=0.0, dy=0.0, dz=0.0, speed=float(self.rng.uniform(0.75, 1.0)))
        if len(held):
            h = int(held[0])
            self.attempt_open = False
            bxy = obs.bin_xy[h]
            d = np.linalg.norm(g[:2] - bxy)
            if self.failure == "drop" and g[2] > 0.05 and d > 0.05 and self.rng.random() < 0.5:
                self.failure = None
                return Candidate("release", h, -1, nominal()), "fail_drop"
            if d < 0.012:
                p = nominal()
                return Candidate("place", h, h, p), "expert"
            p = nominal()
            p["dx"], p["dy"] = np.clip(self.rng.normal(0, 0.003, 2), -0.006, 0.006)
            return Candidate("carry", h, h, p), "expert"
        # nothing held
        if q[5] < 0.15:  # jaw closed / closing: open it (after a place, or a failed grasp)
            self.attempt_open = False
            return Candidate("release", -1, -1, nominal()), "expert"
        unsorted = [i for i in range(3) if not obs.sorted_mask[i]]
        if not unsorted:
            return Candidate("home", -1, -1, nominal()), "expert"
        if self.target not in unsorted:
            d = [np.linalg.norm(obs.cube_pos[i][:2] - g[:2]) for i in unsorted]
            self.target = unsorted[int(np.argmin(d))]
        t = self.target
        if not self.attempt_open:
            self._new_attempt()
            self.attempts_on[t] = self.attempts_on.get(t, 0) + 1
        aim = obs.cube_pos[t][:2] + self.attempt_offset
        dxy = np.linalg.norm(g[:2] - aim)
        p = nominal()
        p["dx"], p["dy"] = float(self.attempt_offset[0]), float(self.attempt_offset[1])
        # after repeated failures on the same cube, rotate the grasp by 90 deg (e.g. cube against a bin wall)
        p["yaw_flip"] = float((self.attempts_on.get(t, 0) % 4 >= 2) != self.force_flip)
        if self.failure == "early_close" and dxy < 0.012 and g[2] > HOVER_Z - 0.015:
            self.failure = None
            self.attempt_open = False
            return Candidate("grasp", t, -1, nominal()), "fail_early_close"
        if dxy > 0.009 and g[2] > GRASP_Z + 0.012:
            return Candidate("reach", t, -1, p), "expert"
        if getattr(self, "fresh", False) and self.recover_from_hover and g[2] < HOVER_Z - 0.015:
            return Candidate("reach", t, -1, p), "expert"  # new attempt: re-approach from hover (re-observe)
        self.fresh = False
        if dxy > 0.012:  # low and off target: go back up via approach (lifts first)
            return Candidate("reach", t, -1, p), "expert"
        if g[2] > GRASP_Z + 0.006:
            p["speed"] = float(self.rng.uniform(0.6, 0.9))
            return Candidate("descend", t, -1, p), "expert" if self.failure != "offset" else "fail_offset"
        self.attempt_open = False
        if self.failure == "offset":
            self.failure = None
        return Candidate("grasp", t, -1, nominal()), "expert"
