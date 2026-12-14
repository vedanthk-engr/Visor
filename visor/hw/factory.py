"""Construct backends: pure sim, Mock hardware (hidden sim-to-real gaps), real SO-101 (+ USB camera)."""
from __future__ import annotations

import numpy as np

from visor.hw.backend import HardwareBackend, SimBackend
from visor.hw.camera import MockCamera
from visor.hw.mock_world import Gaps, MockWorld
from visor.hw.robot import MockRobot


def make_sim_backend(scene=None) -> SimBackend:
    from visor.sim.scene import Scene
    return SimBackend(scene or Scene())


def make_mock_backend(gaps: Gaps | None = None, seed: int = 0, with_depth: bool = True, cam_params: dict | None = None,
                      safety_cfg: dict | None = None, use_safety: bool = True, world: MockWorld | None = None):
    """Mock hardware: a hidden MockWorld with ``gaps``, a MockRobot, a MockCamera and the real safety layer.

    ``cam_params``: calibrated camera parameters (default: the NOMINAL twin camera — i.e. no camera calibration; the
    true mock camera pose differs by ``gaps.cam_shift_m / cam_rot_deg``).
    """
    from visor.sim.scene import Scene
    world = world or MockWorld(gaps or Gaps(), Scene(), seed=seed)
    robot = MockRobot(world)
    robot.connect()
    cam = MockCamera(world, with_depth=with_depth)
    if cam_params is None:
        twin = Scene()
        cam_params = twin.camera_params()
        twin.close()
    safety = None
    if use_safety:
        from visor.hw.safety_real import RealSafety
        safety = RealSafety(robot, world.scene.ik, **(safety_cfg or {}))
        safety.connect()
    return HardwareBackend(robot, cam, world.scene.ik, cam_params, safety=safety, world=world)
