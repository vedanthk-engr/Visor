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
    from visor.profile import V4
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

    packs: dict = {}

    def pack(mode, which="auto"):
        """Verified model set of a camera mode (refuses a set that was trained for the other mode)."""
        from visor.modes import find_pack
        if (mode, which) not in packs:
            packs[mode, which] = find_pack(cfg, mode, which)
        return packs[mode, which]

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
            elif c["cmd"] == "wrist_fault":         # demo and tests: unplug or freeze the wrist camera
                from visor.hw.camera import StreamFault
                f = be.wrist_fault
                if f is not None:
                    f.kind, f.at = c.get("kind", ""), 0.0
                else:
                    be.wrist_fault = StreamFault(c.get("kind", ""))
            elif c["cmd"] == "crash":               # tests: crash isolation
                import os
                os._exit(3)
            elif c["cmd"] == "quit":
                quitting.set()
                be.stop.set()
                wake.set()
    threading.Thread(target=listen, daemon=True).start()
    reach = make_reach_check(mir.scene)
    if V4:
        for m in ("overhead_wrist", "overhead_only"):
            model(pack(m).wm)
    elif wm_path:
        model(wm_path)
    # compile the numba kernels now, not during the first decision
    mir.scene.reset(sample_scene(850000, "standard", reach))
    from visor.planning.mpc import VisorAgent, make_estimator
    from visor.hw.backend import SimBackend
    est = make_estimator(SimBackend(mir.scene))
    if V4:
        mir.scene.want_depth = False
        b0 = SimBackend(mir.scene)
        b0.use_depth = False
        est = make_estimator(b0)
    rgb, depth = mir.scene.observe_camera()
    est.detect_bins(rgb, depth)
    est.seed_cubes(rgb, depth)
    if V4:
        from visor.control.primitives import PARK_Q
        from visor.perception.wrist_estimator import WristEstimator
        WristEstimator(mir.scene.wrist_mount(), be.ik).look(mir.scene.observe_wrist(), np.asarray(PARK_Q, float), np.zeros((3, 2)) + [0.1, -0.2])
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
        cam_mode = c.get("camera_mode") or cfg.get("camera_mode", "overhead_only")
        try:
            status("starting", seed=seed, condition=cond, mode=mode, source=source, run_id=run_id)
            ecfg, path, fb, pname = cfg, c.get("ckpt") or wm_path, None, ""
            if V4:
                pk = pack(cam_mode, c.get("pack", "auto"))
                ecfg, path, pname = pk.config(cfg), c.get("ckpt") or pk.wm, pk.name
                if cam_mode == "overhead_wrist":
                    o = pack("overhead_only")
                    fb = (o.config(cfg), model(o.wm))
            if source == "arm":
                from visor.hw.arm_reader import camera_opposite
                if camera_opposite():                            # the wrist networks learned the other side: use geometry
                    ecfg = dict(ecfg, wrist=dict(ecfg.get("wrist") or {}, held_head="geometry"))
            wm = model(path) if mode == "full" else None
            bus.header = dict(source=source, run_id=run_id, checkpoint_id=wm.checkpoint_id if wm else "")
            gaps = None
            if source == "mock":
                from visor.hw.mock_world import Gaps
                gaps = Gaps.random(np.random.default_rng(seed), float(c.get("gaps_level", 1.0))).to_dict()
            be.prepare(source, seed, gaps, c.get("disturb", ""))
            be.use_wrist = cam_mode == "overhead_wrist"
            from visor.hw.mock_world import Gaps as _G
            mir.configure(sample_scene(850000, "standard", reach)) if mir.mock is not None else None
            from visor.hw.arm_reader import camera_opposite
            if source == "arm" and camera_opposite():            # this camera hangs down: no virtual cube close to the base
                from visor.hw.camera_guard import sample_real
                scfg = sample_real(seed, cond)
            else:
                scfg = sample_scene(seed, cond, reach)
            agent = VisorAgent(be, ecfg, wm, mode=mode, seed=seed + 17)
            agent.fallback = fb
            agent.realtime = True
            agent.disturber = None
            if source == "arm":
                # a person moves the arm, not the planner: every decision starts fresh from the measured pose. All that
                # relies on executed commands is off (planning ahead, surprise, stall, un-jam, nudges, fold-away looks).
                agent.base_override = list(scfg.base)            # the scene is virtual, its base is known
                agent.early = agent.pipeline = agent.pipe_fresh = agent.use_surprise = False
                agent.unjam_on = agent.nudge_on = agent.stall.active = False
                agent.careful_p, agent.max_looks = 1.0, 0
                agent.pc = dict(agent.pc, max_plan_steps=10**6)
            bridge = TelemetryBridge(agent, bus)
            bridge.size = (960, 720)
            agent.on_start = lambda ag, best, info, obs, rec: bridge.on_plan(ag, rec)
            agent.on_final = lambda ag, obs: bridge.publish_perception(ag, obs, bridge.step, final=True)
            agent.on_event = bridge.on_event
            bridge.marker("episode_start", f"{source} {cond} seed {seed} {mode}")
            status("running", seed=seed, condition=cond, mode=mode, source=source, run_id=run_id, camera_mode=cam_mode, pack=pname)
            summ = agent.run_episode(scfg)
            bridge.marker("episode_end", "success" if summ["success"] else f"{summ['cubes_correct']}/3 sorted")
            bus.publish(S.EpisodeSummary(
                t=be.time, seed=seed, condition=cond, mode=mode, success=bool(summ["success"]),
                cubes_correct=int(summ["cubes_correct"]), time_s=float(summ["sim_time_s"]), retries=int(summ["retries"]),
                surprises=int(summ["surprises"]), stalls=int(summ.get("stalls", 0)), estops=int(summ["estops"]),
                latency_mean_ms=float(summ["latency_mean_ms"]), latency_p95_ms=float(summ["latency_p95_ms"]),
                extra=dict(calib={k: v for k, v in (summ.get("calib") or {}).items() if k != "true_base"},
                           pipeline=summ["pipeline"], expert=summ["expert"], pause_p95_ms=summ["pause_p95_ms"],
                           pause_mean_ms=summ["pause_mean_ms"], camera_mode=summ.get("camera_mode"),
                           fallback=summ.get("fallback"))))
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
