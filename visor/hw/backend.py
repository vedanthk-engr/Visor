"""Backends: what the VISOR agent needs from "the world", identical for pure sim, Mock hardware and the real SO-101.

The agent only uses: ``ik`` (the twin's kinematics, robot base frame), ``ctrl`` (last commanded target), ``joints()``,
``step(target)`` (one 20 Hz control period), ``observe_camera()``, ``camera_params()``, ``reset_episode()``, ``time``,
``robot_state()``, plus ``gt_sorted()`` / ``n_collisions()`` for scoring (``None`` / 0 on real hardware, where the
outcome is scored from the final camera image + operator confirmation).
"""
from __future__ import annotations

import time as _time
from collections import deque

import mujoco
import numpy as np

from visor.hw.robot import STALL_CURRENT_A, STALL_TORQUE_NM, RobotInterface, RobotState


class SimBackend:
    """The v1 path: the agent drives a MuJoCo :class:`~visor.sim.scene.Scene` directly (ground truth available)."""
    source = "sim"
    use_depth = True              # False: the agent gets the colour picture only, like the real webcam (v4 default)
    wrist_fault = None            # StreamFault: the wrist camera fails during the episode (tests, demo)

    def __init__(self, scene):
        self.scene = scene
        self.ik = scene.ik

    def __getattr__(self, name):
        # v1 tools (dashboard, prediction evidence) call Scene methods on agent.sc directly
        if name == "scene":
            raise AttributeError(name)
        return getattr(self.scene, name)

    @property
    def ctrl(self) -> np.ndarray:
        return self.scene.ctrl

    @ctrl.setter
    def ctrl(self, v) -> None:
        self.scene.ctrl = np.asarray(v, float)

    @property
    def time(self) -> float:
        return float(self.scene.d.time)

    def joints(self) -> np.ndarray:
        return self.scene.joints()

    def step(self, target: np.ndarray) -> dict:
        return self.scene.step(target)

    def observe_camera(self):
        rgb, depth = self.scene.observe_camera()
        return rgb, (depth if self.use_depth else None)

    def camera_params(self) -> dict:
        return self.scene.camera_params()

    def observe_wrist(self):
        """Newest wrist picture as a Frame (v4), or None."""
        from visor.hw.camera import Frame
        t = float(self.time)
        take = lambda: Frame(rgb=self.scene.observe_wrist(), t=t)
        return self.wrist_fault(t, take) if self.wrist_fault is not None else take()

    def wrist_mount(self) -> dict:
        """Wrist camera relative to the gripper + intrinsics, as calibrated."""
        return self.scene.wrist_mount()

    def reset_episode(self, scfg, park_q: np.ndarray) -> None:
        sc = self.scene
        sc.reset(scfg)
        sc.d.qpos[:6] = park_q
        sc.ctrl = np.asarray(park_q, float).copy()
        sc.d.ctrl[:] = park_q
        sc._hist = [np.asarray(park_q, float).copy()] * 3
        mujoco.mj_forward(sc.m, sc.d)

    def robot_state(self) -> RobotState:
        d = self.scene.d
        load = np.clip(d.actuator_force[:6] / STALL_TORQUE_NM, -1, 1)
        return RobotState(t=float(d.time), q=d.qpos[:6].copy(), qd=d.qvel[:6].copy(), q_cmd=self.scene.ctrl.copy(),
                          load=load, current=0.05 + np.abs(load) * STALL_CURRENT_A, temperature=np.full(6, 30.0),
                          voltage=np.full(6, 12.0))

    def gt_sorted(self) -> np.ndarray | None:
        return self.scene.sorted_mask()

    def n_collisions(self) -> int:
        return int(self.scene.events["collision"])


class StreamSimBackend(SimBackend):
    """The twin with the live runtime's timing, but deterministic: the last ``LAG`` targets are still executing when
    ``step`` returns, and reads wait for them unless the agent looks early. Offline evaluation therefore makes exactly
    the kind of decisions the app makes, with a planner that always meets its 100 ms budget."""
    LAG = 2

    def __init__(self, scene):
        super().__init__(scene)
        self._q: deque = deque()
        self._cmd = None
        self._early = False

    @property
    def ctrl(self) -> np.ndarray:
        return self._cmd if self._cmd is not None else self.scene.ctrl

    @ctrl.setter
    def ctrl(self, v) -> None:
        self.flush()
        self._cmd = None
        self.scene.ctrl = np.asarray(v, float)

    def step(self, target: np.ndarray) -> dict:
        self._cmd = np.asarray(target, float).copy()
        self._q.append(self._cmd)
        info: dict = dict(collision=False)
        while len(self._q) > self.LAG:
            info = self.scene.step(self._q.popleft())
        return info

    def flush(self) -> None:
        if not self._early:
            while self._q:
                self.scene.step(self._q.popleft())

    def look_early(self) -> np.ndarray:
        """Freeze time for one look; returns the command the arm is following at this moment."""
        self._early = True
        return self.scene.ctrl.copy()

    def look_done(self) -> None:
        self._early = False

    @property
    def time(self) -> float:
        return float(self.scene.d.time) + 0.05 * len(self._q)

    def joints(self) -> np.ndarray:
        self.flush()
        return super().joints()

    def observe_camera(self):
        self.flush()
        return super().observe_camera()

    def observe_wrist(self):
        self.flush()
        return super().observe_wrist()

    def robot_state(self) -> RobotState:
        self.flush()
        return super().robot_state()

    def gt_sorted(self) -> np.ndarray | None:
        self.flush()
        return super().gt_sorted()

    def n_collisions(self) -> int:
        self.flush()
        return super().n_collisions()

    def reset_episode(self, scfg, park_q: np.ndarray) -> None:
        self._q.clear()
        self._cmd, self._early = None, False
        super().reset_episode(scfg, park_q)


class HardwareBackend:
    """Any :class:`RobotInterface` + camera (Mock or real). Every command goes through ``safety`` when given
    (:class:`visor.hw.safety_real.RealSafety`), which may clamp, hold or refuse it.

    ``world`` (MockWorld) is only set for the mock: it provides ground truth for scoring and the operator's scene set-up.
    ``cam_params`` are the CALIBRATED camera parameters (never the hidden true pose of the mock world).
    """
    use_depth = True

    def __init__(self, robot: RobotInterface, camera, ik, cam_params: dict, dt: float = 0.05, safety=None, world=None,
                 wrist=None, wrist_cam: dict | None = None):
        self.wrist = wrist              # second camera (overhead_wrist) and its calibrated mount
        self.wrist_cam = wrist_cam
        self.robot = robot
        self.camera = camera
        self.ik = ik
        self.cam = cam_params
        self.dt = dt
        self.safety = safety
        self.world = world
        self.scene = world.scene if world is not None else None
        self.source = robot.source
        self._st: RobotState = robot.read_state()
        self.ctrl = self._st.q.copy()
        self.on_state = None            # callback(RobotState) after every control step (telemetry)
        self.on_frame = None            # callback(Frame) after every camera read (telemetry)
        self.guard = None               # v5: visor.safety.guard.SafetyGuard (stop devices, zone, force supervisor)

    @property
    def time(self) -> float:
        return float(self._st.t)

    def joints(self) -> np.ndarray:
        return self._st.q.copy()

    def robot_state(self) -> RobotState:
        return self._st

    def step(self, target: np.ndarray) -> dict:
        target = np.asarray(target, float)
        info = {"collision": False}
        if self.safety is not None:
            sent, events = self.safety.command(target, self._st)
            info["safety"] = events
            self.ctrl = sent.copy()
        else:
            self.robot.send_joint_targets(target)
            self.ctrl = target.copy()
        n0 = self.n_collisions()
        self.robot.wait_tick(self.dt)
        self._st = self.robot.read_state()
        if self.safety is not None:
            info["safety"] = info.get("safety", []) + self.safety.monitor(self._st)
        if self.guard is not None:
            info["safety"] = info.get("safety", []) + self.guard.tick(self._st)
        info["collision"] = self.n_collisions() > n0
        if self.on_state:
            self.on_state(self._st)
        return info

    def observe_camera(self):
        f = self.camera.read()
        if self.on_frame:
            self.on_frame(f)
        if self.guard is not None:
            self.guard.frame(self.time, f.rgb, self._st.q)
        return f.rgb, (f.depth if self.use_depth else None)

    def camera_params(self) -> dict:
        return dict(self.cam)

    def observe_wrist(self):
        if self.wrist is None:
            return None
        try:
            f = self.wrist.read()
        except Exception:                # unplugged: the agent falls back to the overhead camera alone
            return None
        if f is not None and self.on_frame:
            f.meta["camera"] = "wrist"
            self.on_frame(f)
        if f is not None and self.source == "real":
            f.t = self.time - (_time.time() - f.t)      # picture age on the robot's clock
        return f

    def wrist_mount(self) -> dict | None:
        return self.wrist_cam

    def reset_episode(self, scfg, park_q: np.ndarray) -> None:
        if self.world is not None:       # mock: the "operator" lays out the scene; the arm starts parked
            self.world.reset(scfg, park_q)
            if hasattr(self.robot, "q_cmd"):
                self.robot.q_cmd = np.asarray(park_q, float).copy()
            self._st = self.robot.read_state()
            self.ctrl = np.asarray(park_q, float).copy()
            if self.safety is not None:
                self.safety.reset(self.ctrl)
        else:                            # real: drive to park slowly through the safety layer
            self._st = self.robot.read_state()
            self.ctrl = self._st.q.copy()
            if self.safety is not None:
                self.safety.reset(self.ctrl)
            q0 = self._st.q.copy()
            for k in range(1, 61):
                self.step(q0 + (np.asarray(park_q) - q0) * min(1.0, k / 40))

    def gt_sorted(self) -> np.ndarray | None:
        return self.world.scene.sorted_mask() if self.world is not None else None

    def n_collisions(self) -> int:
        return int(self.world.scene.events["collision"]) if self.world is not None else 0
