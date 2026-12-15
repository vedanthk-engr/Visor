"""Process C: the VISOR agent. Runs one episode per ``start`` command on the remote world and publishes its reasoning."""
from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import numpy as np


class WireBus:
    """``bus.publish`` for :class:`TelemetryBridge`, straight onto a ZeroMQ PUB socket (msgpack)."""

    def __init__(self, sock):
        self.sock, self.lock = sock, threading.Lock()
        self.header: dict = {}

    def publish(self, msg) -> None:
        from visor.telemetry import schema as S
        for k, v in self.header.items():
            if getattr(msg, k) in ("", 0, None):
                setattr(msg, k, v)
        msg.wall = msg.wall or time.time()
        with self.lock:
            self.sock.send(S.to_msgpack(msg))

    def raw(self, msg: dict) -> None:
        from visor.runtime import wire
        with self.lock:
            wire.send(self.sock, msg)


def run(ring_name: str, ports: dict, cfg: dict, wm_path: str | None, root: str) -> None:
    import zmq

    from visor.runtime import wire
    from visor.runtime.mirror import Mirror
    from visor.runtime.remote import RemoteBackend, Stopped
    from visor.runtime.ring import Ring
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    from visor.telemetry import schema as S
    from visor.telemetry.agent_bridge import TelemetryBridge

    ring = Ring(ring_name)
    ctx = zmq.Context()
    out = wire.pub(ctx, ports["planner_ev"], hwm=1000)
    inbox = wire.pull(ctx, ports["planner_cmd"])
    world = wire.push(ctx, ports["world_cmd"])
    render = wire.push(ctx, ports["render_cmd"])
    bus = WireBus(out)
    status = lambda st, **kw: bus.raw(dict(type="session", state=st, **kw))
    mir = Mirror()
    be = RemoteBackend(ring, world, mir)
    r = ring.wait(lambda r: True, 30)
    be.epoch = int(r["epoch"])                      # after a restart: continue the world's numbering
    be.on_reset = lambda m: (wire.send(render, dict(cmd="scene", **m)), bus.raw(dict(type="scene", **m)))
    models: dict = {}

    def model(path):
        if path not in models:
            from visor.models.ensemble import WorldModelEnsemble
            from visor.models.fused import FusedEnsemble
            e = WorldModelEnsemble.load(path)
            e._fused = FusedEnsemble(e)
            e._fused.predict(np.zeros((48, e.dim), np.float32), np.zeros((48, 16, 6), np.float32))
            models[path] = e
        return models[path]

    job: dict = {}
    wake, quitting = threading.Event(), threading.Event()

    def listen():
        while not quitting.is_set():
            c = wire.dec.decode(inbox.recv())
            if c["cmd"] == "start":
                job.clear()
                job.update(c)
                be.stop.set()
                wake.set()
            elif c["cmd"] == "stop":
                be.stop.set()
            elif c["cmd"] == "crash":               # tests: crash isolation
                import os
                os._exit(3)
            elif c["cmd"] == "quit":
                quitting.set()
                be.stop.set()
                wake.set()
    threading.Thread(target=listen, daemon=True).start()
    reach = make_reach_check(mir.scene)
    if wm_path:
        model(wm_path)
    # compile the numba kernels now, not during the first decision
    mir.scene.reset(sample_scene(850000, "standard", reach))
    from visor.planning.mpc import VisorAgent, make_estimator
    from visor.hw.backend import SimBackend
    est = make_estimator(SimBackend(mir.scene))
    rgb, depth = mir.scene.observe_camera()
    est.detect_bins(rgb, depth)
    est.seed_cubes(rgb, depth)
    bus.raw(dict(type="proc", name="planner", status="ready"))
    status("idle")
    while not quitting.is_set():
        if not wake.wait(0.5):
            bus.raw(dict(type="proc", name="planner", status="ready"))    # repeated: a late subscriber misses the first
            continue
        wake.clear()
        if quitting.is_set():
            break
        c = dict(job)
        be.stop.clear()
        seed, cond, mode, source = int(c["seed"]), c["condition"], c.get("mode", "full"), c.get("source", "sim")
        run_id = c.get("run_id", "")
        try:
            status("starting", seed=seed, condition=cond, mode=mode, source=source, run_id=run_id)
            path = c.get("ckpt") or wm_path
            wm = model(path) if mode == "full" else None
            bus.header = dict(source=source, run_id=run_id, checkpoint_id=wm.checkpoint_id if wm else "")
            gaps = None
            if source == "mock":
                from visor.hw.mock_world import Gaps
                gaps = Gaps.random(np.random.default_rng(seed), float(c.get("gaps_level", 1.0))).to_dict()
            be.prepare(source, seed, gaps, c.get("disturb", ""))
            from visor.hw.mock_world import Gaps as _G
            mir.configure(sample_scene(850000, "standard", reach)) if mir.mock is not None else None
            scfg = sample_scene(seed, cond, reach)
            agent = VisorAgent(be, cfg, wm, mode=mode, seed=seed + 17)
            agent.realtime = True
            agent.disturber = None
            bridge = TelemetryBridge(agent, bus)
            bridge.size = (960, 720)
            agent.on_start = lambda ag, best, info, obs, rec: bridge.on_plan(ag, rec)
            bridge.marker("episode_start", f"{source} {cond} seed {seed} {mode}")
            status("running", seed=seed, condition=cond, mode=mode, source=source, run_id=run_id)
            summ = agent.run_episode(scfg)
            bridge.marker("episode_end", "success" if summ["success"] else f"{summ['cubes_correct']}/3 sorted")
            bus.publish(S.EpisodeSummary(
                t=be.time, seed=seed, condition=cond, mode=mode, success=bool(summ["success"]),
                cubes_correct=int(summ["cubes_correct"]), time_s=float(summ["sim_time_s"]), retries=int(summ["retries"]),
                surprises=int(summ["surprises"]), stalls=int(summ.get("stalls", 0)), estops=int(summ["estops"]),
                latency_mean_ms=float(summ["latency_mean_ms"]), latency_p95_ms=float(summ["latency_p95_ms"]),
                extra=dict(calib={k: v for k, v in (summ.get("calib") or {}).items() if k != "true_base"},
                           pipeline=summ["pipeline"], expert=summ["expert"], pause_p95_ms=summ["pause_p95_ms"],
                           pause_mean_ms=summ["pause_mean_ms"])))
            status("done", success=bool(summ["success"]), cubes_correct=int(summ["cubes_correct"]),
                   message=f"{summ['cubes_correct']}/3 sorted in {summ['sim_time_s']:.0f} s")
        except Stopped:
            status("stopped", message="stopped by the operator")
        except Exception as e:                      # keep the process alive, show the error
            traceback.print_exc()
            status("error", message=f"{type(e).__name__}: {e}")
        if not wake.is_set():
            be._send(cmd="finish")
    ring.close()
    ctx.destroy(linger=0)
