"""Process B: cameras. Renders the active cameras from a mirror of the world and publishes JPEG frames.

Only the cameras of the current camera mode are rendered. Always renders the newest state and drops nothing else on the
way: consumers keep only the latest frame. v4 shows the pictures as the webcams deliver them (lens, exposure, noise).
"""
from __future__ import annotations

import time
import traceback
from dataclasses import replace

import numpy as np


class View:
    """One camera at display size."""

    def __init__(self, sc, key: str, size):
        import mujoco
        self.sc, self.key, self.lens = sc, key, None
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
        if self.lens is not None:                          # same look as the pictures the planner works on
            self.sensor.set_look(replace(self.sc.sensor[self.key].look, jpeg=0))
        self.gain = np.asarray(mock.gaps.color_gain, np.float32) if mock is not None and self.lens is None and self.key == "overhead" else None

    def shoot(self) -> np.ndarray:
        self.ren.update_scene(self.sc.d, camera=self.cam)
        img = self.ren.render()
        if self.lens is not None:
            return self.sensor(self.lens(img), float(self.sc.d.time))
        return img if getattr(self, "gain", None) is None else np.clip(img * self.gain, 0, 255).astype(np.uint8)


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
    while True:
        for c in wire.drain(cmd):
            if c["cmd"] == "quit":
                for v in views.values():
                    v.ren.close()
                ring.close()
                ctx.destroy(linger=0)
                return
            if c["cmd"] == "scene":
                try:
                    mir.configure(SceneConfig(**c["scene"]), c.get("source", "sim"), int(c.get("seed", 0)), c.get("gaps"))
                    epoch = int(c["epoch"])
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
            if name == "wrist" and fault == "drop":
                continue
            if name == "wrist" and fault == "freeze" and frozen is not None:
                jpg = frozen
            else:
                jpg = simplejpeg.encode_jpeg(np.ascontiguousarray(v.shoot()), quality=quality, colorspace="RGB",
                                             colorsubsampling="420", fastdct=True)
                frozen = jpg if name == "wrist" else frozen
            sent[name] += 1
            wire.send(out, dict(type="frame", camera=name, t=float(r["t"]), wall=float(r["wall"]), seq=last, n=sent[name],
                                w=v.w, h=v.h, jpeg=jpg, render_ms=round(ms, 2)))
        ms = 0.9 * ms + 0.1 * (time.perf_counter() - t0) * 1000
