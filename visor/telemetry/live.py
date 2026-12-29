"""Live feed of a physical arm: joint state and camera pictures go to the bus from threads of their own.

The control loop looks, plans and waits; a window that only hears from it freezes at exactly those moments. Here the servo
bus and the cameras are read for the window independently of the planner, in every phase (limp, running, holding, parking).
The feed only reads what the bus thread and the grab threads already hold: it never commands and never captures.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from visor.telemetry import schema as S


def rounded(x, n=4):
    return [round(float(v), n) for v in np.asarray(x).ravel()]


def joint_msg(st, step: int, q_cmd) -> S.JointState:
    return S.JointState(t=float(st.t), wall=float(st.t) if st.t > 1e9 else 0.0, step=step, q=rounded(st.q), qd=rounded(st.qd), q_cmd=rounded(q_cmd),
                        load=rounded(st.load), current=rounded(st.current, 3), temperature=rounded(st.temperature, 1), voltage=rounded(st.voltage, 2))


def picture_msg(camera: str, rgb: np.ndarray, t: float, wall: float, step: int, width: int, quality: int, overlay=None) -> S.Frame:
    h, w = rgb.shape[:2]
    W = min(w, width)
    H = round(W * h / w)
    img = rgb if (w, h) == (W, H) else cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return S.Frame(t=t, wall=wall, step=step, camera=camera, jpeg=jpg.tobytes(), w=W, h=H, overlay=overlay or {})


class LiveFeed:
    """``be``: a HardwareBackend with source "real". ``step`` / ``overlay`` are set by the telemetry bridge."""

    def __init__(self, be, bus, hz: float = 40.0, fps: float = 25.0, width: int = 640, quality: int = 70):
        self.be, self.bus = be, bus
        self.hz, self.fps, self.width, self.q = hz, fps, width, quality
        self.step, self.overlay = -1, {}
        self.pictures = False                 # on while the arm runs; while placing the station shows its own annotated picture
        self._end = threading.Event()
        self._last: dict = {}
        self.threads = [threading.Thread(target=self._states, name="live-state", daemon=True)]
        self.threads += [threading.Thread(target=self._pictures, args=(k,), name=f"live-{k}", daemon=True) for k in ("overhead", "wrist")]

    def start(self) -> "LiveFeed":
        for t in self.threads:
            t.start()
        return self

    def close(self) -> None:
        self._end.set()
        for t in self.threads:
            if t.is_alive():
                t.join(timeout=1.0)

    def _states(self) -> None:
        last, nxt = 0.0, time.perf_counter()
        while not self._end.is_set():
            try:
                st = self.be.robot.read_state()
                if st is not None and st.t != last:          # a bus that stopped answering shows up as an old state, not as a fresh one
                    last = st.t
                    self.bus.publish(joint_msg(st, self.step, self.be.ctrl if st.torque_enabled and self.pictures else st.q))
            except Exception as e:                            # display only
                self._say("state", e)
            nxt = max(nxt + 1.0 / self.hz, time.perf_counter())
            self._end.wait(max(0.001, nxt - time.perf_counter()))

    def _pictures(self, key: str) -> None:
        seq, nxt = None, time.perf_counter()
        while not self._end.is_set():
            cam = getattr(self.be, "camera" if key == "overhead" else "wrist", None)
            if self.pictures and cam is not None:
                try:
                    f = cam.read()
                    n = getattr(f, "seq", None)
                    if f is not None and (n != seq or n is None) and time.time() - f.t < 2.0:
                        seq = n
                        self.bus.publish(picture_msg(key, f.rgb, f.t, f.t, self.step, self.width if key == "overhead" else 480, self.q,
                                                     self.overlay if key == "overhead" else None))
                except Exception as e:
                    self._say(key, e)
                    self._end.wait(0.5)
            nxt = max(nxt + 1.0 / self.fps, time.perf_counter())
            self._end.wait(max(0.002, nxt - time.perf_counter()))

    def _say(self, what: str, e: Exception) -> None:
        if self._last.get(what) != repr(e):
            self._last[what] = repr(e)
            print(f"[live] {what}: {e!r}")
