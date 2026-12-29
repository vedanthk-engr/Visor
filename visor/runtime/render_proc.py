"""Process B: cameras. Renders the active cameras from a mirror of the world and publishes JPEG frames.

Only the cameras of the current camera mode are rendered. Always renders the newest state and drops nothing else on the
way: consumers keep only the latest frame. While the real arm is watched, the pictures come from the physical cameras. v4 shows the pictures as the webcams deliver them (lens, exposure, noise).
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np


class View:
    """One camera at display size."""

    def __init__(self, sc, key: str, size):
        import mujoco
        self.sc, self.key, self.lens = sc, key, None
        self.side = sc.camera_opposite
        w, h = size
        self.cam = "wrist_cam" if key == "wrist" else "overhead"
        if getattr(sc, "webcam", False):
            from visor.cameras import Lens, Sensor
            s = sc.specs[key]
            w, h = int(w), round(w * s.h / s.w)           # the shape of the real picture: 16:9 overhead, 4:3 wrist
            self.lens = Lens(replace(s, w=w, h=h, f=s.f * w / s.w))
            self.sensor = Sensor(w, h)
        self.w, self.h = w, h
        self.ren = mujoco.Renderer(sc.m, h, w)

    def new_episode(self, mock) -> None:
        if self.side != self.sc.camera_opposite:
            self.side = self.sc.camera_opposite
            self.sc.upload_mount(self.ren)
        if self.lens is not None:                          # same look as the pictures the planner works on
            self.sensor.set_look(replace(self.sc.sensor[self.key].look, jpeg=0))
        self.gain = np.asarray(mock.gaps.color_gain, np.float32) if mock is not None and self.lens is None and self.key == "overhead" else None

    def shoot(self) -> np.ndarray:
        self.ren.update_scene(self.sc.d, camera=self.cam)
        img = self.ren.render()
        if self.lens is not None:
            return self.sensor(self.lens(img), float(self.sc.d.time))
        return img if getattr(self, "gain", None) is None else np.clip(img * self.gain, 0, 255).astype(np.uint8)


class LiveCamera:
    """The physical camera behind a view while the real arm is watched. Opened and reopened by its own thread, so a missing
    or slow camera never holds up the other pictures; without a fresh picture the view shows the twin's (marked virtual)."""
    STALE_S, RETRY_S = 1.0, 3.0

    def __init__(self, key: str, size, opener=None):
        self.key, self.size, self.opener = key, size, opener or self._open
        self.cam, self.error, self.n = None, "", -1
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name=f"live-{key}", daemon=True)
        self._th.start()

    @staticmethod
    def _open(key: str):
        from visor.hw.factory import open_usb_camera
        from visor.paths import load_config
        root = Path(__file__).resolve().parents[2]
        cfg = load_config(root / "config.yaml")
        hw = cfg.setdefault("hw", {})
        hw["cameras"] = str(root / hw.get("cameras", "calib/cameras.yaml"))
        return open_usb_camera(cfg, key)

    def _loop(self) -> None:
        while not self._stop.is_set():
            cam, t0 = None, time.time()
            try:
                cam = self.opener(self.key)
                cam.out_size = self.size
                cam.connect()
                self.cam, t0 = cam, time.time()
                while not self._stop.wait(0.2):
                    f = cam._frame
                    if time.time() - (f.t if f is not None else t0) > 2 * self.STALE_S:
                        raise RuntimeError("the camera stopped sending pictures")
                    self.error = ""
            except Exception as e:
                self.error = str(e)
            finally:
                self.cam = None
                if cam is not None:
                    try:
                        cam.disconnect()
                    except Exception:
                        pass
            self._stop.wait(self.RETRY_S)

    def latest(self):
        """Newest picture, or None when there is no fresh one."""
        c = self.cam
        f = c._frame if c is not None else None
        return f if f is not None and time.time() - f.t < self.STALE_S else None

    def close(self) -> None:
        self._stop.set()
        self._th.join(4.0)


def run(ring_name: str, ports: dict, size=(960, 720), wrist=(480, 360), fps: float = 30.0, quality: int = 80,
        active=("overhead", "wrist")) -> None:
    import simplejpeg
    import zmq

    from visor.runtime import wire
    from visor.runtime.mirror import Mirror
    from visor.runtime.ring import Ring
    from visor.sim.randomize import SceneConfig
    ring = Ring(ring_name)
    ctx = zmq.Context()
    out = wire.pub(ctx, ports["frames"], hwm=4)
    cmd = wire.pull(ctx, ports["render_cmd"])
    mir = Mirror()
    sc = mir.scene
    sc.m.vis.quality.shadowsize = 2048
    views = {"overhead": View(sc, "overhead", size), "wrist": View(sc, "wrist", wrist)}
    active = tuple(active)
    fault, frozen = "", None                               # injected failure of the wrist stream
    sent = {k: 0 for k in views}
    wire.send(out, dict(type="proc", name="render", status="ready"))
    last, nxt, epoch = -1, time.perf_counter(), -1
    ms = 0.0
    lives: dict[str, LiveCamera] = {}                      # physical cameras, only while the real arm is watched
    watching = False

    def set_lives() -> None:
        want = set(active) if watching else set()
        for k in set(lives) - want:
            lives.pop(k).close()
        for k in want - set(lives):
            lives[k] = LiveCamera(k, (views[k].w, views[k].h))
    while True:
        for c in wire.drain(cmd):
            if c["cmd"] == "quit":
                watching = False
                set_lives()
                for v in views.values():
                    v.ren.close()
                ring.close()
                ctx.destroy(linger=0)
                return
            if c["cmd"] == "scene":
                try:
                    mir.configure(SceneConfig(**c["scene"]), c.get("source", "sim"), int(c.get("seed", 0)), c.get("gaps"))
                    epoch = int(c["epoch"])
                    watching = c.get("source") == "arm" and (os.environ.get("VISOR_ARM") != "demo" or os.environ.get("VISOR_LIVE_CAMERAS") == "1")
                    set_lives()
                    for v in views.values():
                        v.new_episode(mir.mock)
                except Exception:
                    traceback.print_exc()
            elif c["cmd"] == "fps":
                fps = float(c["value"])
            elif c["cmd"] == "quality":
                quality = int(c["value"])
            elif c["cmd"] == "cameras":                    # the mode changed: render only what it uses
                active = tuple(k for k in c["active"] if k in views)
                fault, frozen = "", None
                set_lives()
            elif c["cmd"] == "wrist_fault":
                fault, frozen = c.get("kind", ""), None
        now = time.perf_counter()
        if now < nxt:
            time.sleep(min(0.002, nxt - now))
            continue
        nxt = max(nxt + 1.0 / fps, now - 0.5 / fps)
        r = ring.latest()
        if r is None or r["epoch"] != epoch or r["seq0"] == last:
            continue
        last = int(r["seq0"])
        t0 = time.perf_counter()
        mir.sync(r, full=False)
        for name in active:
            v = views[name]
            live = lives.get(name)
            pic = live.latest() if live is not None else None
            if pic is not None and pic.seq == live.n:
                continue                                   # nothing new from this camera yet
            if name == "wrist" and fault == "drop":
                continue
            if name == "wrist" and fault == "freeze" and frozen is not None:
                jpg = frozen
            else:
                if pic is not None:
                    live.n = pic.seq
                jpg = simplejpeg.encode_jpeg(np.ascontiguousarray(v.shoot() if pic is None else pic.rgb), quality=quality, colorspace="RGB",
                                             colorsubsampling="420", fastdct=True)
                frozen = jpg if name == "wrist" else frozen
            sent[name] += 1
            wire.send(out, dict(type="frame", camera=name, t=float(r["t"]), wall=float(r["wall"]) if pic is None else pic.t, seq=last, n=sent[name],
                                w=v.w, h=v.h, jpeg=jpg, render_ms=round(ms, 2), real=pic is not None,
                                error=live.error if live is not None and pic is None else ""))
        ms = 0.9 * ms + 0.1 * (time.perf_counter() - t0) * 1000
