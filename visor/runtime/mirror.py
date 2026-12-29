"""A process-local copy of the world, synced from the state ring: used for rendering and geometry, never stepped."""
from __future__ import annotations

import mujoco
import numpy as np


class Mirror:
    """Holds a :class:`~visor.sim.scene.Scene` and writes ring records into it."""

    def __init__(self):
        from visor.sim.scene import Scene
        self.scene = Scene()
        self.mock = None
        self.epoch = -1

    def configure(self, scfg, source: str = "sim", seed: int = 0, gaps: dict | None = None) -> None:
        """New episode: lights, table, base and (Mock) the hidden camera pose of the mock rig."""
        from visor.hw.mock_world import Gaps, MockWorld
        if self.mock is not None:
            self.mock.apply_gaps(Gaps())
            self.mock = None
        from visor.hw.arm_reader import camera_opposite
        self.scene.set_camera_side(source == "arm" and camera_opposite())
        self.scene.apply_config(scfg)
        if source == "mock":
            self.mock = MockWorld(Gaps(**(gaps or {})), self.scene, seed=seed)
        if getattr(self.scene, "webcam", False):
            self.scene._new_looks(scfg.seed)        # webcam appearance of this episode, the same in every process

    def sync(self, r, full: bool = True) -> None:
        sc = self.scene
        m, d = sc.m, sc.d
        d.time = float(r["t"])
        d.qpos[:], d.qvel[:] = r["qpos"], r["qvel"]
        d.ctrl[:] = r["ctrl"]
        sc.ctrl = r["ctrl"].copy()
        m.body_pos[sc.bin_bids, :2] = r["bins"]
        d.mocap_pos[:3] = r["mocap"]
        m.light_diffuse[[sc.key_light, sc.fill_light]] = r["light"]
        sc.events["collision"] = int(r["collisions"])
        if full:
            mujoco.mj_forward(m, d)
        else:                                  # enough for rendering
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_camlight(m, d)
