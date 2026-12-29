"""Starts, watches and restarts the runtime processes; the only place that knows their ports and the ring name."""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time

import zmq

from visor.runtime import wire
from visor.runtime.ring import Ring


def _die_with_parent() -> None:
    """A killed app must not leave the simulation, renderer or planner running without a supervisor."""
    parent = mp.parent_process()

    def wait():
        parent.join()
        time.sleep(1.0)                  # a normal shutdown has already ended this process by now
        os._exit(0)
    if parent is not None:
        threading.Thread(target=wait, daemon=True, name="parent-watch").start()


def _world(*a):
    _die_with_parent()
    from visor.runtime.world_proc import run
    run(*a)


def _render(*a):
    _die_with_parent()
    from visor.runtime.render_proc import run
    run(*a)


def _planner(*a):
    _die_with_parent()
    from visor.runtime.planner_proc import run
    run(*a)


class Supervisor:
    """``start()`` spawns A/B/C; ``watch()`` (call ~1 Hz) restarts a dead process without touching the others."""

    def __init__(self, cfg: dict, wm_path: str | None, root: str = ".", render: bool = True):
        self.cfg, self.wm_path, self.root = cfg, wm_path, root
        self.mp = mp.get_context("spawn")
        self.ring = Ring(create=True)
        names = ["world_cmd", "world_ev", "render_cmd", "frames", "planner_cmd", "planner_ev"]
        self.ports = dict(zip(names, wire.free_ports(len(names))))
        self.ctx = zmq.Context()
        self.procs: dict = {}
        self.restarts: dict = {}
        self.events: list = []
        rt = (cfg.get("runtime") or {})
        self.specs = {
            "world": (_world, (self.ring.name, self.ports, dict(cfg.get("hw") or {}))),
            "planner": (_planner, (self.ring.name, self.ports, cfg, wm_path, str(root))),
        }
        if render:
            self.specs["render"] = (_render, (self.ring.name, self.ports, tuple(rt.get("overhead", (960, 720))),
                                              tuple(rt.get("wrist", (480, 360))), float(rt.get("camera_fps", 30)),
                                              int(rt.get("jpeg_quality", 80)), self.cameras(cfg.get("camera_mode"))))
        self.to = {"world": wire.push(self.ctx, self.ports["world_cmd"]),
                   "planner": wire.push(self.ctx, self.ports["planner_cmd"]),
                   "render": wire.push(self.ctx, self.ports["render_cmd"])}
        self.stopping = False

    @staticmethod
    def cameras(mode: str | None) -> tuple:
        """Cameras that are rendered in a mode. Configurations older than v4 always show both."""
        from visor.cameras import CameraRig
        return ("overhead", "wrist") if mode is None else tuple(CameraRig(mode).active)

    def _spawn(self, name: str) -> None:
        fn, args = self.specs[name]
        p = self.mp.Process(target=fn, args=args, name=f"visor-{name}", daemon=True)
        p.start()
        self.procs[name] = p

    def start(self) -> "Supervisor":
        for n in self.specs:
            self._spawn(n)
        return self

    def send(self, proc: str, **m) -> None:
        wire.send(self.to[proc], m)

    def watch(self) -> list[str]:
        """Restart dead processes; returns the names of those that had died."""
        if self.stopping:
            return []
        dead = [n for n, p in self.procs.items() if not p.is_alive()]
        for n in dead:
            self.restarts[n] = self.restarts.get(n, 0) + 1
            if self.restarts[n] <= 20:
                self._spawn(n)
        return dead

    def alive(self) -> dict:
        return {n: p.is_alive() for n, p in self.procs.items()}

    def close(self) -> None:
        self.stopping = True
        for n in self.procs:
            self.send(n, cmd="quit")
        t0 = time.time()
        for p in self.procs.values():
            p.join(max(0.1, 3 - (time.time() - t0)))
            if p.is_alive():
                p.terminate()
        self.ring.close()
        self.ctx.destroy(linger=0)
