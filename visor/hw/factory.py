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
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    c = data.get(key)
    if not c:
        raise KeyError(f"{p} has no {key!r} camera: run scripts/hw_cameras.py")
    s = load_specs()[key]
    from visor.hw import devices
    have = devices.cameras()
    i = devices.camera_index(key, c, have)
    device = next((x["name"] for x in have if x["index"] == i), None)
    c = devices.camera_settings(key, data, device)
    name = "camera.yaml" if key == "overhead" else "wrist_camera.yaml"
    return USBCamera(i, *s.capture, fps=s.fps, exposure=c.get("exposure"), gain=c.get("gain"),
                     wb_kelvin=c.get("wb_kelvin", 4500), auto_wb=bool(c.get("auto_wb", False)), device=device,
                     calib_file=f"{hw.get('calib_dir', 'calib')}/{name}", out_size=(s.w, s.h))


class Opening:
    """The USB cameras connect in the background, each in its own thread, while the program loads and the arm connects."""

    def __init__(self, cfg: dict, keys):
        import threading
        self.cfg = cfg
        self.cams, self.err, self.done = {}, {}, {k: threading.Event() for k in keys}
        for k in keys:
            threading.Thread(target=self._open, args=(cfg, k), daemon=True, name=f"open-{k}").start()

    def _open(self, cfg, k) -> None:
        import threading
        try:
            c = open_usb_camera(cfg, k)
            c.connect()
            self.cams[k] = c
        except BaseException as e:
            self.err[k] = e
        self.done[k].set()
        threading.Event().wait()                 # DirectShow objects like the thread that made them to stay

    def get(self, k):
        if not self.done[k].wait(40):
            raise RuntimeError(f"the {k} camera did not start within 40 s")
        if k in self.err:                        # once more, on its own
            print(f"[camera] {k}: {self.err[k]}; trying again")
            c = open_usb_camera(self.cfg, k)
            c.connect()
            self.cams[k] = c
        return self.cams[k]


def make_real_backend(cfg: dict, cam_params: dict, safety_cfg: dict | None = None, slow: bool = True, camera=None,
                      use_saved_base: bool = True, opening: Opening | None = None):
    """Real SO-101 + USB camera + RealSafety. Connects the bus and camera with TORQUE OFF; the caller turns torque on
    only through ``backend.safety.connect()`` after the operator's typed confirmation (scripts/run_real.py)."""
    from visor.control.ik import IKSolver
    from visor.cameras import mode_of
    from visor.hw.arm_reader import find_port
    from visor.hw.robot import SO101Robot
    from visor.hw.safety_real import RealSafety
    from visor.hw.touch import saved_base
    hw = cfg.get("hw", {})
    base = saved_base(hw.get("calib_dir", "calib"), hw.get("robot_id", "visor_so101")) if use_saved_base else None
    ik = IKSolver()                       # kinematic twin (no physics scene on the real path)
    robot = SO101Robot(find_port(hw.get("port")), hw.get("robot_id", "visor_so101"))
    cam = camera or (None if opening else open_usb_camera(cfg, "overhead"))     # ``camera``: one that the caller has already opened
    wrist = wrist_cam = None
    if mode_of(cfg) == "overhead_wrist":
        from visor.hw.calibrate import load_wrist_camera
        wrist = None if opening else open_usb_camera(cfg, "wrist")
        wrist_cam = load_wrist_camera(hw.get("calib_dir", "calib"))
        if wrist_cam is None:
            raise FileNotFoundError("wrist camera not calibrated: run scripts/hw_calibrate.py wrist, or use --camera-mode overhead_only")
    robot.connect()
    if opening is not None:
        cam, wrist = opening.get("overhead"), opening.get("wrist") if mode_of(cfg) == "overhead_wrist" else None
    else:
        if camera is None:
            cam.connect()
        if wrist is not None:
            wrist.connect()
    safety = RealSafety(robot, ik, slow=slow, **(safety_cfg or {}))
    from visor.hw.camera_guard import CameraClearance, camera_down
    opposite = camera_down(hw)
    if opposite:
        safety.camera_guard = CameraClearance()
    be = HardwareBackend(robot, cam, ik, cam_params, dt=1.0 / hw.get("control_hz", 20), safety=safety, world=None, wrist=wrist,
                         wrist_cam=wrist_cam)
    be.fixed_base, be.camera_opposite = base, opposite
    return be
