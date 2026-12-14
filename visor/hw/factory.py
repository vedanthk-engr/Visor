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


def make_mock_backend(gaps: Gaps | None = None, seed: int = 0, with_depth: bool = True, cam_params="calibrate",
                      safety_cfg: dict | None = None, use_safety: bool = True, world: MockWorld | None = None,
                      slow: bool = False):
    """Mock hardware: a hidden MockWorld with ``gaps``, a MockRobot, a MockCamera and the real safety layer.

    ``cam_params``: "calibrate" (default) runs the Stage 4 intrinsics + table calibration on the hidden world first,
    exactly like the operator does on the real rig; "nominal" uses the twin's nominal camera (no calibration: the true
    mock camera differs by ``gaps.cam_shift_m / cam_rot_deg / fovy_scale``); or pass a camera dict.
    """
    from visor.sim.scene import Scene
    world = world or MockWorld(gaps or Gaps(), Scene(), seed=seed)
    robot = MockRobot(world)
    robot.connect()
    cam = MockCamera(world, with_depth=with_depth)
    if isinstance(cam_params, str) and cam_params == "calibrate":
        from visor.hw.calibrate import calibrate_camera_mock
        cam_params = calibrate_camera_mock(world, MockCamera(world, with_depth=False), seed)
        if cam_params is None:
            print("[mock] camera calibration failed: using the nominal camera")
    if cam_params is None or (isinstance(cam_params, str) and cam_params == "nominal"):
        twin = Scene()
        cam_params = twin.camera_params()
        twin.close()
    safety = None
    if use_safety:
        from visor.hw.safety_real import RealSafety
        safety = RealSafety(robot, world.scene.ik, slow=slow, **(safety_cfg or {}))
        safety.connect()
    return HardwareBackend(robot, cam, world.scene.ik, cam_params, safety=safety, world=world)


def make_real_backend(cfg: dict, cam_params: dict, safety_cfg: dict | None = None, slow: bool = True):
    """Real SO-101 + USB camera + RealSafety. Connects the bus and camera with TORQUE OFF; the caller turns torque on
    only through ``backend.safety.connect()`` after the operator's typed confirmation (scripts/run_real.py)."""
    from visor.control.ik import IKSolver
    from visor.hw.camera import USBCamera
    from visor.hw.robot import SO101Robot
    from visor.hw.safety_real import RealSafety
    hw = cfg.get("hw", {})
    ik = IKSolver()                       # kinematic twin (no physics scene on the real path)
    calib = hw.get("calib_dir", "calib")
    robot = SO101Robot(hw.get("port", "COM3"), hw.get("robot_id", "visor_so101"))
    cam = USBCamera(hw.get("camera_index", 0), *hw.get("camera_capture", [1280, 720]),
                    calib_file=f"{calib}/camera.yaml", out_size=tuple(hw.get("camera_out", [640, 480])))
    robot.connect()
    cam.connect()
    safety = RealSafety(robot, ik, slow=slow, **(safety_cfg or {}))
    return HardwareBackend(robot, cam, ik, cam_params, dt=1.0 / hw.get("control_hz", 20), safety=safety, world=None)
