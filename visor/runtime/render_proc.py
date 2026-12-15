"""Process B: cameras. Renders the overhead and wrist cameras from a mirror of the world and publishes JPEG frames.

Always renders the newest state and drops nothing else on the way: consumers keep only the latest frame.
"""
from __future__ import annotations

import time
import traceback

import numpy as np


def run(ring_name: str, ports: dict, size=(960, 720), wrist=(480, 360), fps: float = 30.0, quality: int = 80) -> None:
    import mujoco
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
    R = {"overhead": mujoco.Renderer(sc.m, size[1], size[0]), "wrist": mujoco.Renderer(sc.m, wrist[1], wrist[0])}
    cam = {"overhead": "overhead", "wrist": "wrist_cam"}
    wire.send(out, dict(type="proc", name="render", status="ready"))
    last, nxt, epoch = -1, time.perf_counter(), -1
    ms = 0.0
    while True:
        for c in wire.drain(cmd):
            if c["cmd"] == "quit":
                for r in R.values():
                    r.close()
                ring.close()
                ctx.destroy(linger=0)
                return
            if c["cmd"] == "scene":
                try:
                    mir.configure(SceneConfig(**c["scene"]), c.get("source", "sim"), int(c.get("seed", 0)), c.get("gaps"))
                    epoch = int(c["epoch"])
                except Exception:
                    traceback.print_exc()
            elif c["cmd"] == "fps":
                fps = float(c["value"])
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
        for name, ren in R.items():
            ren.update_scene(sc.d, camera=cam[name])
            img = ren.render()
            if name == "overhead" and mir.mock is not None:          # the mock camera's colour cast is visible too
                img = np.clip(img * np.asarray(mir.mock.gaps.color_gain, np.float32), 0, 255).astype(np.uint8)
            jpg = simplejpeg.encode_jpeg(np.ascontiguousarray(img), quality=quality, colorspace="RGB",
                                         colorsubsampling="420", fastdct=True)
            wire.send(out, dict(type="frame", camera=name, t=float(r["t"]), wall=float(r["wall"]), seq=last,
                                w=ren.width, h=ren.height, jpeg=jpg, render_ms=round(ms, 2)))
        ms = 0.9 * ms + 0.1 * (time.perf_counter() - t0) * 1000
