"""The agent's view of a world that runs in another process (same interface as ``SimBackend`` / ``HardwareBackend``).

``step(target)`` queues the target in the world process and returns while at most ``lookahead`` targets are waiting,
so the arm always has its next set-point; anything that reads the world first waits until the queue has been executed.
"""
from __future__ import annotations

import threading

import numpy as np

from visor.hw.robot import RobotState
from visor.runtime import wire
from visor.runtime.mirror import Mirror


class Stopped(Exception):
    """The operator stopped the episode (or the world was reset / e-stopped) while the agent was acting."""


class _SafetyView:
    """What the agent needs to know about the safety layer that lives in the world process."""
    speed_scale = 1.0


class RemoteBackend:
    def __init__(self, ring, cmd_sock, mirror: Mirror, lookahead: int = 1):
        self.ring = ring
        self.cmd = cmd_sock
        self.lock = threading.Lock()
        self.mir = mirror
        self.scene = mirror.scene
        self.ik = mirror.scene.ik
        self.lookahead = lookahead
        self.source = "sim"
        self.safety = None
        self.epoch, self.sent = 0, 0
        self.ctrl = np.zeros(6)
        self.stop = threading.Event()
        self.camera = None
        self.cam = None
        self.use_depth = True              # set by the agent from its configuration (v4: False)
        self.use_wrist = False             # overhead_wrist: calibrate and read the second camera
        self.wrist = self.wrist_cal = None
        self.wrist_fault = None            # StreamFault injected from the app
        self.disturb = ""
        self.gaps: dict | None = None
        self.seed = 0
        self._snap = None                  # the state the current early look is based on
        self.on_reset = None               # callback(scfg) after the world has been reset

    # ------------------------------------------------------------------ plumbing
    def _send(self, **m) -> None:
        with self.lock:
            wire.send(self.cmd, m)

    def _wait(self, cond, timeout: float = 30.0):
        def ok(r):
            return self.stop.is_set() or r["epoch"] != self.epoch or r["state"] == 4 or cond(r)
        while True:
            r = self.ring.wait(ok, timeout)
            if self.stop.is_set() or (r is not None and (r["epoch"] != self.epoch or r["state"] == 4)):
                raise Stopped()
            if r is not None:
                return r
            last = self.ring.latest()
            if last is None or last["state"] != 2:          # waiting is normal only while paused
                raise TimeoutError("the world process does not answer")

    # ------------------------------------------------------------------ early look (no pause between chunks)
    def look_early(self) -> np.ndarray:
        """Freeze the newest state for one look while the last targets still execute; returns the command that the arm
        follows in that state."""
        r = self._wait(lambda r: r["done"] >= self.sent - 1 - self.lookahead).copy()
        self._snap = r
        return r["ctrl"].copy()

    def look_done(self) -> None:
        self._snap = None

    def flush(self):
        """Wait until every target sent so far has been executed; returns that state."""
        if self._snap is not None:
            return self._snap
        r = self._wait(lambda r: r["done"] >= self.sent)
        if self.source != "sim":
            self.ctrl = r["ctrl"].copy()                    # what the safety layer really let through
        return r

    # ------------------------------------------------------------------ agent interface
    def step(self, target) -> dict:
        if self.stop.is_set():
            raise Stopped()
        self.ctrl = np.asarray(target, float).copy()
        self._send(cmd="target", epoch=self.epoch, q=self.ctrl.tolist())
        self.sent += 1
        self._wait(lambda r: r["done"] >= self.sent - 1 - self.lookahead)
        return dict(collision=False)

    @property
    def time(self) -> float:
        return float(self.ring.latest()["t"])

    def joints(self) -> np.ndarray:
        return self.flush()["q"].copy()

    def robot_state(self) -> RobotState:
        r = self.flush()
        return RobotState(t=float(r["t"]), q=r["q"].copy(), qd=r["qd"].copy(), q_cmd=r["ctrl"].copy(),
                          load=r["load"].copy(), current=r["current"].copy(), temperature=r["temperature"].copy(),
                          voltage=r["voltage"].copy())

    def observe_camera(self):
        self.mir.sync(self.flush(), full=False)
        if self.camera is not None:
            f = self.camera.read()
            return f.rgb, f.depth
        return self.scene.observe_camera()

    def observe_wrist(self):
        """Newest wrist picture as a Frame (overhead_wrist)."""
        from visor.hw.camera import Frame
        r = self.flush()
        self.mir.sync(r, full=False)
        t = float(r["t"])
        take = (lambda: self.wrist.read()) if self.wrist is not None else (lambda: Frame(rgb=self.scene.observe_wrist(), t=t))
        return self.wrist_fault(t, take) if self.wrist_fault is not None else take()

    def wrist_mount(self) -> dict:
        return dict(self.wrist_cal) if self.wrist_cal is not None else self.scene.wrist_mount()

    def camera_params(self) -> dict:
        return dict(self.cam) if self.cam is not None else self.scene.camera_params()

    def prepare(self, source: str, seed: int, gaps: dict | None, disturb: str = "") -> None:
        self.source, self.seed, self.gaps, self.disturb = source, int(seed), gaps, disturb
        self.camera = self.cam = self.safety = self.wrist = self.wrist_cal = self.wrist_fault = None

    def reset_episode(self, scfg, park_q) -> None:
        from dataclasses import asdict
        sd = asdict(scfg)
        sd = {k: (np.asarray(v).tolist() if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in sd.items()}
        if self.source == "mock":
            # calibrate on a private copy of the hidden rig first, exactly like the operator does on the real one
            from visor.hw.calibrate import calibrate_camera_mock
            from visor.hw.camera import MockCamera
            self.mir.configure(scfg, "mock", self.seed, self.gaps)
            self.mir.scene.reset(scfg)
            self.mir.mock.apply_gaps(self.mir.mock.gaps)
            self.cam = calibrate_camera_mock(self.mir.mock, MockCamera(self.mir.mock), self.seed)
            if self.use_wrist:
                from visor.hw.calibrate import calibrate_wrist_mock
                self.mir.mock.reset(scfg, park_q)
                self.wrist_cal = calibrate_wrist_mock(self.mir.mock, MockCamera(self.mir.mock, camera="wrist"), self.seed)
            self.safety = _SafetyView()
        self.mir.configure(scfg, self.source, self.seed, self.gaps)
        if self.mir.mock is not None:
            from visor.hw.camera import MockCamera
            self.camera = MockCamera(self.mir.mock, with_depth=self.use_depth)
            if self.use_wrist:
                self.wrist = MockCamera(self.mir.mock, camera="wrist")
        self.epoch += 1
        self.sent = 0
        self._snap = None
        msg = dict(scene=sd, source=self.source, seed=self.seed, gaps=self.gaps, epoch=self.epoch)
        self._send(cmd="reset", park=np.asarray(park_q, float).tolist(), disturb=self.disturb, **msg)
        ep = self.epoch
        r = self.ring.wait(lambda r: r["epoch"] == ep, 20.0)
        if r is None:
            raise TimeoutError("the world process did not reset")
        self.ctrl = np.asarray(park_q, float).copy()
        if self.on_reset:
            self.on_reset(msg)

    def gt_sorted(self):
        self.mir.sync(self.flush())
        return self.scene.sorted_mask()

    def n_collisions(self) -> int:
        return int(self.ring.latest()["collisions"])
