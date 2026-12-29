"""Twin Divergence Monitor (v5 Stage 7): an ideal MuJoCo twin runs in lock-step with the commands sent to the real
(or Mock) arm. At every decision it is compared with what was measured: per-link divergence (twin arm against the
arm at its measured joint angles, forward kinematics) and per-cube divergence (twin cubes against the perceived
cubes), in mm. Then it is re-seeded from the measured joints and the perceived scene, so each comparison covers one
chunk of commands (0.3-0.4 s).

Everything is in the robot base frame (the twin's base sits at the origin), so the perception output drops straight
in. Read-only for the arm: the twin never sends anything; the planner may treat a large cube divergence as a surprise
(``upgrades.twin_surprise_mm``).
"""
from __future__ import annotations

import threading

import mujoco
import numpy as np

LINKS = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]


class TwinShadow:
    def __init__(self, scene_cls=None):
        if scene_cls is None:
            from visor.sim.scene import Scene as scene_cls
        self.sc = scene_cls(simplified_grasp=True)
        self.m = self.sc.m
        self._fk = mujoco.MjData(self.m)              # scratch data: the arm at its measured joints
        self.link_bids = []
        for name in LINKS:
            try:
                self.link_bids.append(self.m.body(name).id)
            except KeyError:
                pass
        if not self.link_bids:                         # model without these names: every arm body below the base
            self.link_bids = [b for b in range(1, self.m.nbody) if b not in set(self.sc.cube_bids) | set(self.sc.bin_bids)][:6]
        self.lock = threading.RLock()
        self.ready = False
        self.n_steps = 0
        self.last: dict | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ lock-step
    def step(self, cmd) -> None:
        """Called with every command actually sent to the arm (after the safety layer)."""
        with self.lock:
            if self.ready:
                self.sc.step(np.asarray(cmd, float))
                self.n_steps += 1

    def snap(self) -> dict | None:
        """The twin as it is now, for a comparison later on (the arm keeps moving while a picture is worked on)."""
        with self.lock:
            if not self.ready or not self.n_steps:
                return None
            return dict(qpos=self.sc.d.qpos.copy(), xpos=self.sc.d.xpos[self.link_bids].copy(), cubes=np.array(self.sc.cube_pos(), float), n=self.n_steps)

    # ------------------------------------------------------------------ compare, then re-seed
    def check(self, q_meas, obs, at: dict | None = None, seed: tuple | None = None) -> dict | None:
        """Divergence since the last re-seed, then re-seed from ``q_meas`` and ``obs`` (base frame). None the first time.
        ``at``: compare with the twin as :meth:`snap` saw it; ``seed``: (joints, observation) to go on from instead."""
        q_meas = np.asarray(q_meas, float)
        with self.lock:
            out = None
            at = at or self.snap()
            if at is not None:
                self._fk.qpos[:] = at["qpos"]
                self._fk.qpos[:6] = q_meas[:6] - self.sc.q_offset
                mujoco.mj_kinematics(self.m, self._fk)
                link = 1000 * np.linalg.norm(at["xpos"] - self._fk.xpos[self.link_bids], axis=1)
                tw = at["cubes"]
                cube = []
                for i in range(3):
                    vis = bool(np.asarray(obs.cube_visible)[i]) if hasattr(obs, "cube_visible") else True
                    srt = bool(np.asarray(obs.sorted_mask)[i]) if hasattr(obs, "sorted_mask") else False
                    cube.append(float(1000 * np.linalg.norm(tw[i, :2] - np.asarray(obs.cube_pos)[i][:2])) if vis and not srt else None)
                known = [c for c in cube if c is not None]
                out = dict(steps=at["n"], link_mm=[round(float(x), 1) for x in link], link_max_mm=round(float(link.max()), 1),
                           cube_mm=[None if c is None else round(c, 1) for c in cube], cube_max_mm=round(max(known), 1) if known else 0.0)
                self.last = out
                self.history.append(out)
            self._seed(*(seed or (q_meas, obs)))
            return out

    def _seed(self, q_meas, obs) -> None:
        sc, d = self.sc, self.sc.d
        if not self.ready:
            from visor.sim.randomize import SceneConfig
            bins = np.asarray(obs.bin_xy, float)[:, :2]
            sc.reset(SceneConfig(seed=0, condition="twin", cube_xy=np.asarray(obs.cube_pos)[:, :2].tolist(),
                                 cube_yaw=np.asarray(obs.cube_yaw, float).tolist(), bin_xy=bins.tolist(), base=[0.0, 0.0, 0.0]))
        else:
            bins = np.asarray(obs.bin_xy, float)[:, :2]
            for j, (x, y) in enumerate(bins):          # bins may have been moved by hand: follow the perception
                sc.m.body_pos[sc.bin_bids[j]][:2] = [x, y]
        d.qvel[:] = 0
        d.qpos[:6] = np.asarray(q_meas, float)[:6] - sc.q_offset
        sc.ctrl = np.asarray(q_meas, float)[:6].copy()
        d.ctrl[:] = sc.ctrl - sc.q_offset
        held = np.asarray(getattr(obs, "held", np.zeros(3)), bool)
        for w in sc.weld_ids:
            d.eq_active[w] = 0
        from visor.sim.scene import yaw_quat
        for i in range(3):
            a = sc.cube_qadr[i]
            p = np.asarray(obs.cube_pos)[i]
            d.qpos[a:a + 3] = [p[0], p[1], max(float(p[2]), 0.0125)]
            d.qpos[a + 3:a + 7] = yaw_quat(float(np.asarray(obs.cube_yaw)[i]))
        mujoco.mj_forward(sc.m, d)
        for i in np.flatnonzero(held):                 # a held cube rides in the jaw
            sc._activate_weld(int(i))
        if hasattr(sc, "_hist"):
            sc._hist = [d.ctrl.copy()] * 3
        self.ready = True
        self.n_steps = 0

    def summary(self) -> dict:
        H = [h for h in self.history if h]
        if not H:
            return dict(n=0)
        L = np.array([h["link_max_mm"] for h in H])
        C = np.array([h["cube_max_mm"] for h in H])
        return dict(n=len(H), link_p50_mm=round(float(np.median(L)), 1), link_p95_mm=round(float(np.percentile(L, 95)), 1),
                    cube_p50_mm=round(float(np.median(C)), 1), cube_p95_mm=round(float(np.percentile(C, 95)), 1),
                    cube_max_mm=round(float(C.max()), 1))
