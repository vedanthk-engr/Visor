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
                      slow: bool = False, wrist: bool = False, wrist_cam="calibrate"):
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
    wr = wc = None
    if wrist:                             # overhead_wrist: the second camera and its mount calibration
        wr = MockCamera(world, camera="wrist")
        if isinstance(wrist_cam, str) and wrist_cam == "calibrate":
            from visor.hw.calibrate import calibrate_wrist_mock
            wc = calibrate_wrist_mock(world, wr, seed)
        elif isinstance(wrist_cam, dict):
            wc = wrist_cam
        wc = wc or world.scene.wrist_mount()
    return HardwareBackend(robot, cam, world.scene.ik, cam_params, safety=safety, world=world, wrist=wr, wrist_cam=wc)


def open_usb_camera(cfg: dict, key: str) -> "object":
    """USB camera ``key`` (overhead / wrist) as assigned by scripts/hw_cameras.py in calib/cameras.yaml."""
    from pathlib import Path

    import yaml

    from visor.cameras import load_specs
    from visor.hw.camera import USBCamera
    hw = cfg.get("hw", {})
    p = Path(hw.get("cameras", "calib/cameras.yaml"))
    if not p.exists():
        raise FileNotFoundError(f"{p}: run scripts/hw_cameras.py first (it finds out which camera is which)")
    c = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get(key)
    if not c:
        raise KeyError(f"{p} has no {key!r} camera: run scripts/hw_cameras.py")
    s = load_specs()[key]
    name = "camera.yaml" if key == "overhead" else "wrist_camera.yaml"
    return USBCamera(int(c["index"]), *s.capture, fps=s.fps, exposure=c.get("exposure"), gain=c.get("gain"),
                     wb_kelvin=c.get("wb_kelvin", 4500), calib_file=f"{hw.get('calib_dir', 'calib')}/{name}", out_size=(s.w, s.h))


def make_real_backend(cfg: dict, cam_params: dict, safety_cfg: dict | None = None, slow: bool = True, camera=None):
    """Real SO-101 + USB camera + RealSafety. Connects the bus and camera with TORQUE OFF; the caller turns torque on
    only through ``backend.safety.connect()`` after the operator's typed confirmation (scripts/run_real.py)."""
    from visor.control.ik import IKSolver
    from visor.cameras import mode_of
    from visor.hw.robot import SO101Robot
    from visor.hw.safety_real import RealSafety
    hw = cfg.get("hw", {})
    ik = IKSolver()                       # kinematic twin (no physics scene on the real path)
    robot = SO101Robot(hw.get("port", "COM3"), hw.get("robot_id", "visor_so101"))
    cam = camera or open_usb_camera(cfg, "overhead")     # ``camera``: one that the caller has already opened
    wrist = wrist_cam = None
    if mode_of(cfg) == "overhead_wrist":
        from visor.hw.calibrate import load_wrist_camera
        wrist = open_usb_camera(cfg, "wrist")
        wrist_cam = load_wrist_camera(hw.get("calib_dir", "calib"))
        if wrist_cam is None:
            raise FileNotFoundError("wrist camera not calibrated: run scripts/hw_calibrate.py wrist, or use --camera-mode overhead_only")
    robot.connect()
    if camera is None:
        cam.connect()
    if wrist is not None:
        wrist.connect()
    safety = RealSafety(robot, ik, slow=slow, **(safety_cfg or {}))
    return HardwareBackend(robot, cam, ik, cam_params, dt=1.0 / hw.get("control_hz", 20), safety=safety, world=None, wrist=wrist,
                           wrist_cam=wrist_cam)
