"""The physical camera behind the app's camera panels while the real arm is watched (render_proc.LiveCamera)."""
import time

import numpy as np

from visor.hw.camera import Frame
from visor.runtime.render_proc import LiveCamera


class FakeCam:
    def __init__(self):
        self._frame, self.out_size, self.open = None, None, False

    def connect(self):
        self.open = True
        self.push(1)

    def push(self, seq):
        w, h = self.out_size
        self._frame = Frame(rgb=np.zeros((h, w, 3), np.uint8), t=time.time(), seq=seq)

    def disconnect(self):
        self.open = False


def until(f, s=3.0):
    t = time.time()
    while not f() and time.time() - t < s:
        time.sleep(0.02)
    return f()


def test_fresh_picture_has_the_view_size_and_a_silent_camera_is_not_shown():
    cam = FakeCam()
    live = LiveCamera("overhead", (96, 54), lambda k: cam)
    assert until(lambda: live.latest() is not None)
    assert live.latest().rgb.shape == (54, 96, 3)
    time.sleep(LiveCamera.STALE_S + 0.1)
    assert live.latest() is None                              # never an old picture shown as live
    assert until(lambda: "stopped" in live.error and not cam.open)
    live.close()


def test_missing_camera_reports_why_and_reconnects(monkeypatch):
    monkeypatch.setattr(LiveCamera, "RETRY_S", 0.1)
    cam, tries = FakeCam(), []

    def opener(k):
        tries.append(k)
        if len(tries) < 3:
            raise RuntimeError("camera 1 could not be opened")
        return cam
    live = LiveCamera("wrist", (48, 36), opener)
    assert until(lambda: "could not be opened" in live.error)
    assert until(lambda: live.latest() is not None)
    live.close()
    assert not cam.open                                       # released for run_real.py
