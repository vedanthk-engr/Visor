"""Process A: the world. Physics at 500 Hz locked to the wall clock, 20 Hz chunk executor, safety, state ring.

The planner streams joint targets; they queue here and each one is held for one 50 ms control period. When the queue
runs dry the executor keeps commanding the last target (the arm holds) and the world keeps running: a slow, paused
or crashed planner can never freeze or speed up time. The same loop drives the pure twin (``sim``) and the Mock
hardware (``mock``), where every target goes through :class:`visor.hw.safety_real.RealSafety`.
The real arm can only be WATCHED from here (``arm``: :mod:`visor.hw.arm_reader`, a bus reader without any write
instruction): its measured joints move the twin among virtual cubes and planner targets are dropped. Only
scripts/run_real.py and scripts/judge_mode.py drive it.
"""
from __future__ import annotations

import math
import time
import traceback
from collections import deque

import mujoco
import numpy as np

from visor.runtime import wire
from visor.runtime.ring import NBODY, NCON, STATE, STATES, Ring

CTRL_SUB, PUB_SUB = 25, 8            # substeps per control period (20 Hz) / per published state (62.5 Hz)
S = {n: i for i, n in enumerate(STATES)}


class World:
    """The physical side: a Scene driven directly, or a MockWorld behind MockRobot + RealSafety."""

    def __init__(self, emit, hw: dict | None = None):
        self.hw = hw or {}
        self.reader = None                                     # source "arm": the physical arm, read-only
        self.follow = False
        from visor.sim.scene import Scene
        self.scene = Scene()
        self.emit = emit
        self.source = "sim"
        self.mock = self.robot = self.safety = None
        self.ctrl = self.scene.ctrl.copy()
        self._rs = None

    def configure(self, source: str, seed: int, gaps: dict | None) -> None:
        from visor.hw.mock_world import Gaps, MockWorld
        if self.mock is not None:
            self.mock.apply_gaps(Gaps())                       # back to the nominal model
        self.source, self.mock, self.robot, self.safety = source, None, None, None
        self.scene.simplified_grasp = source == "arm"          # moved by hand: a gripped virtual cube sticks to the jaw
        from visor.hw.arm_reader import camera_opposite
        self.scene.set_camera_side(source == "arm" and camera_opposite())
        if source != "arm" and self.reader is not None:
            self.reader.close()                                # frees the port for scripts/run_real.py
            self.reader = None
        if source == "arm" and self.reader is None:
            from visor.hw.arm_reader import ArmReader
            self.reader = ArmReader(self.hw.get("port"), self.hw.get("robot_id", "visor_so101")).start()
        if source == "mock":
            from visor.hw.robot import MockRobot
            from visor.hw.safety_real import RealSafety
            self.mock = MockWorld(Gaps(**(gaps or {})), self.scene, seed=seed)
            self.robot = MockRobot(self.mock)
            self.robot.connect()
            self.safety = RealSafety(self.robot, self.scene.ik)
            self.safety.on_event = lambda e: self.emit(dict(type="safety", kind=e.kind, severity=e.severity,
                                                            joint=int(e.joint), value=float(e.value),
                                                            limit=float(e.limit), detail=str(e.detail), t=float(e.t)))
            self.safety.connect()

    def reset(self, scfg, park_q) -> None:
        sc, park_q = self.scene, np.asarray(park_q, float)
        if self.mock is not None:
            self.mock.reset(scfg, park_q)
            self.robot.q_cmd = park_q.copy()
            self.robot.log.clear()
            self.safety.reset(park_q)
        else:
            sc.reset(scfg)
            sc.d.qpos[:6] = park_q
            sc.d.qvel[:] = 0
            sc.d.ctrl[:] = park_q
            mujoco.mj_forward(sc.m, sc.d)
        sc.ctrl = park_q.copy()
        self.ctrl = park_q.copy()
        self.arm_q = park_q[:5].copy()   # arm: smoothed measured pose (mj_step moves the joints on by itself)
        self.follow = False              # arm: stay parked until the planner has seen every virtual cube once

    def command(self, target: np.ndarray) -> None:
        """Start one control period with this joint target."""
        if self.mock is not None:
            st = self.robot.read_state()
            self.safety.monitor(st)
            sent, _ = self.safety.command(target, st)
            self.ctrl = np.asarray(sent, float).copy()
        elif self.source == "arm":
            self.follow = True                                 # the target itself is dropped: nothing reaches the arm
        else:
            self.ctrl = np.asarray(target, float).copy()
            self.scene.d.ctrl[:] = self.ctrl
            self.scene.ctrl = self.ctrl.copy()

    def advance(self, n: int) -> None:
        if self.mock is not None:
            self.robot.wait_tick(n * self.scene.m.opt.timestep)
        elif self.source == "arm":
            self._mirror_arm(n)
        else:
            mujoco.mj_step(self.scene.m, self.scene.d, n)

    def _mirror_arm(self, n: int) -> None:
        """Physics for the virtual cubes; the arm joints are set to the measured ones. Only the gripper is a motor, so
        the virtual jaw stops at a virtual cube although the real jaw closes on air."""
        sc, d, dt = self.scene, self.scene.d, self.scene.m.opt.timestep
        st = self.reader.state if self.reader is not None else None
        goal = st.q if st is not None and self.follow else None
        for _ in range(n):
            if goal is not None:
                v = np.clip((goal[:5] - self.arm_q) / 0.03, -8, 8)               # 30 ms smoothing, 8 rad/s at most
                d.qpos[:5], d.qvel[:5] = self.arm_q, v
                d.ctrl[:5], d.ctrl[5] = self.arm_q, goal[5]
                self.arm_q = self.arm_q + v * dt
            mujoco.mj_step(sc.m, d)
        self.ctrl = np.r_[d.qpos[:5], d.qpos[5] if goal is None else goal[5]]     # every plan starts from where the arm is
        sc.ctrl = self.ctrl.copy()
        sc._update_welds()

    def robot_state(self):
        if self.source == "arm" and self.follow and self.reader is not None and self.reader.state is not None:
            from dataclasses import replace
            st, d = self.reader.state, self.scene.d
            if not self.scene.held().any():
                return st
            from visor.hw.robot import STALL_TORQUE_NM         # a virtual cube in the jaw: its width and grip force
            load = st.load.copy()
            load[5] = np.clip(d.actuator_force[5] / STALL_TORQUE_NM, -1, 1)
            return replace(st, q=np.r_[st.q[:5], d.qpos[5]], load=load)
        if self.mock is not None:
            return self.robot.read_state()
        from visor.hw.backend import SimBackend
        if self._rs is None:
            self._rs = SimBackend(self.scene)
        return self._rs.robot_state()


def fill(rec, w: World, light0) -> None:
    """Copy the world into a ring record."""
    sc, m, d = w.scene, w.scene.m, w.scene.d
    rs = w.robot_state()
    rec["t"] = d.time
    rec["qpos"], rec["qvel"] = d.qpos, d.qvel
    rec["q"], rec["qd"], rec["ctrl"], rec["load"] = rs.q, rs.qd, w.ctrl, rs.load
    rec["current"], rec["temperature"], rec["voltage"] = rs.current, rs.temperature, rs.voltage
    bp = m.body_pos[sc.base_bid]
    bq = m.body_quat[sc.base_bid]
    rec["base"] = [bp[0], bp[1], 2 * math.atan2(bq[3], bq[0])]
    rec["bins"] = m.body_pos[sc.bin_bids][:, :2]
    rec["mocap"] = d.mocap_pos[:3]
    rec["light"] = m.light_diffuse[[sc.key_light, sc.fill_light]]
    rec["xpos"][:] = d.xpos[:NBODY]
    rec["xquat"][:] = d.xquat[:NBODY]
    rec["grasp"] = d.site_xpos[sc.site_grasp]
    n = 0
    f = np.zeros(6)
    for k in range(d.ncon):
        if n == NCON:
            break
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)
        jaw = sc.jaw_geom[g1] or sc.jaw_geom[g2]
        mujoco.mj_contactForce(m, d, k, f)
        fr = c.frame.reshape(3, 3)
        rec["con"][n] = [*c.pos, *(fr.T @ f[:3]), 1.0 if jaw else 0.0]
        n += 1
    rec["ncon"] = n
    rec["held"], rec["sorted"] = sc.held(), sc.sorted_mask()


def run(ring_name: str, ports: dict, hw: dict | None = None) -> None:
    """Process entry point."""
    import gc

    import psutil
    import zmq

    from visor.sim.disturb import TYPES, Disturber
    from visor.sim.randomize import SceneConfig
    try:
        p = psutil.Process()
        p.nice(psutil.HIGH_PRIORITY_CLASS if hasattr(psutil, "HIGH_PRIORITY_CLASS") else 0)
    except Exception:
        pass
    ring = Ring(ring_name)
    ctx = zmq.Context()
    cmd, ev = wire.pull(ctx, ports["world_cmd"]), wire.pub(ctx, ports["world_ev"])
    emit = lambda m: wire.send(ev, m)
    w = World(emit, hw)
    last_arm = 0.0
    rec = np.zeros((), STATE)
    rec["speed"] = 1.0
    q: deque = deque()
    state, epoch, recv, done, starved, estops = S["idle"], 0, 0, 0, 0, 0
    speed, fast = 1.0, False
    disturber, coll_prev, col0 = None, 0, 0
    hold_from = None                         # substep at which the arm ran out of targets
    sub, next_ctrl, next_pub = 0, 0, 0       # substeps since the epoch started; next control / publish boundary
    active = False                           # a planner target is being executed in this control period
    wall0, sub0 = time.perf_counter(), 0     # pacing anchor
    rtf_t, rtf_sub, rtf = time.perf_counter(), 0, 1.0
    dt = w.scene.m.opt.timestep
    last_perf = 0.0
    gc.collect()
    gc.freeze()
    gc.disable()                             # cycles are collected while idle only

    def publish():
        rec["wall"], rec["epoch"], rec["state"] = time.time(), epoch, state
        rec["recv"], rec["done"], rec["starved"], rec["estops"] = recv, done, starved, estops
        rec["rtf"], rec["speed"], rec["collisions"] = rtf, speed, w.scene.events["collision"]
        rec["collision"] = w.scene.events["collision"] > coll_prev
        fill(rec, w, None)
        ring.write(rec)

    publish()
    emit(dict(type="proc", name="world", status="ready"))
    stop = False
    while not stop:
        # ---------------------------------------------------------------- commands
        for c in wire.drain(cmd):
            k = c.get("cmd")
            try:
                if k == "target":
                    if c["epoch"] == epoch and state not in (S["estop"], S["idle"]):
                        q.append(np.asarray(c["q"], float))
                        recv += 1
                elif k == "reset":
                    if disturber is not None:
                        disturber.restore(w.scene)
                    scfg = SceneConfig(**c["scene"])
                    w.configure(c.get("source", "sim"), int(c.get("seed", 0)), c.get("gaps"))
                    w.reset(scfg, c["park"])
                    disturber = None
                    kind = c.get("disturb") or ""
                    if kind in TYPES:
                        disturber = Disturber(kind, scfg.seed)
                        disturber.on_reset(w.scene)
                        w.scene.d.qpos[:6] = c["park"]
                        w.scene.d.qvel[:6] = 0
                        mujoco.mj_forward(w.scene.m, w.scene.d)
                    q.clear()
                    epoch, recv, done, starved = int(c["epoch"]), 0, 0, 0
                    coll_prev, hold_from = 0, None
                    rec["npause"], rec["pause_ms"] = 0, 0.0
                    state, active = S["running"], False
                    sub = next_ctrl = next_pub = 0
                    wall0, sub0 = time.perf_counter(), 0
                    rtf_t, rtf_sub = wall0, 0
                    gc.collect()
                    publish()
                elif k == "pause" and state == S["running"]:
                    state = S["paused"]
                    publish()
                elif k == "resume" and state == S["paused"]:
                    state = S["running"]
                    wall0, sub0, rtf_t, rtf_sub = time.perf_counter(), sub, time.perf_counter(), sub
                elif k == "finish":                       # episode over: keep the world alive, refuse targets
                    if state not in (S["estop"],):
                        q.clear()
                        state = S["idle"]
                elif k == "estop":
                    q.clear()
                    estops += 1
                    hold = w.robot_state().q.copy()
                    if w.safety is not None:
                        w.safety.estop(c.get("source", "app"))
                    else:
                        w.command(hold)                   # twin: controlled stop = hold the measured pose
                    if state == S["paused"]:
                        wall0, sub0 = time.perf_counter(), sub
                    state, active = S["estop"], False
                    emit(dict(type="marker", kind="estop", label=c.get("source", "app"), t=float(w.scene.d.time)))
                    publish()
                elif k == "speed":
                    speed = float(np.clip(c["value"], 0.1, 8.0))
                    wall0, sub0 = time.perf_counter(), sub
                elif k == "fast":                         # benchmarks / batch use: run as fast as possible
                    fast = bool(c["value"])
                elif k == "disturb":
                    kind = c["kind"]
                    if kind == "wrong_bin":
                        disturber = Disturber(kind, int(c.get("seed", time.time_ns() % 100000)))
                        disturber.on_reset(w.scene)
                    else:
                        disturber = Disturber(kind, int(c.get("seed", time.time_ns() % 100000)))
                        disturber.t = {"bin_moved": 400, "lighting_change": 250, "occlusion": 200}.get(kind, 0)
                    emit(dict(type="marker", kind="disturbance", label=kind, t=float(w.scene.d.time)))
                elif k == "quit":
                    stop = True
            except Exception as e:
                traceback.print_exc()
                emit(dict(type="proc", name="world", status="error", detail=repr(e)))
        now = time.perf_counter()
        if w.reader is not None and now - last_arm > 0.25:
            last_arm = now
            emit(dict(type="arm", **w.reader.info()))
        if state == S["paused"]:
            if now - last_perf > 0.1:
                last_perf = now
                publish()
            time.sleep(0.002)
            continue
        # ---------------------------------------------------------------- pacing
        due = sub + CTRL_SUB if fast else sub0 + int((now - wall0) * speed / dt)
        if due - sub > 50:                                # > 100 ms behind (the machine stalled): drop that time
            wall0, sub0, due = now, sub, sub
        if q and not active and state == S["running"] and next_ctrl > sub:
            next_ctrl, due = sub, max(due, sub + 1)       # a target arrived while the arm was holding: start it now
        if due <= sub:
            time.sleep(0.0005)
            continue
        while sub < due:
            if sub >= next_ctrl:                          # ---- a control period starts
                rec["late_ms"] = 1000 * max(0.0, (time.perf_counter() - wall0) - (sub - sub0) * dt / speed)
                col0 = w.scene.events["collision"]
                if q and state == S["running"]:
                    if hold_from is not None:
                        rec["pause_ms"], hold_from = (sub - hold_from) * dt * 1000, None
                        rec["npause"] += 1
                    w.command(q.popleft())
                    active = True
                else:
                    if hold_from is None and recv:
                        hold_from = sub
                    if state == S["running"] and recv:
                        starved += 1
                    if w.mock is not None and state == S["running"]:
                        w.command(w.ctrl)                 # the executor itself keeps the hardware watchdog fed
                next_ctrl = sub + CTRL_SUB
            n = min(due, next_ctrl, next_pub) - sub if next_pub > sub else min(due, next_ctrl) - sub
            w.advance(n)
            sub += n
            ended = sub >= next_ctrl
            if ended:                                     # ---- the control period is over
                hit = w.scene.events["collision"] > col0 if w.mock is not None else w.scene.arm_collision()
                w.scene.events["collision"] = col0 + int(hit)
                done += int(active)
                active = False
                if disturber is not None:
                    was = disturber.info.get("applied")
                    disturber.on_step(w.scene)
                    if disturber.info.get("applied") and not was:
                        emit(dict(type="marker", kind="disturbed", label=disturber.kind, t=float(w.scene.d.time)))
            if sub >= next_pub or ended:
                if sub >= next_pub:
                    next_pub = sub + PUB_SUB
                t1 = time.perf_counter()
                if t1 - rtf_t > 0.5:
                    rtf = (sub - rtf_sub) * dt / (t1 - rtf_t)
                    rtf_t, rtf_sub = t1, sub
                publish()
                coll_prev = w.scene.events["collision"]
            if ended and q:
                break                                     # take new commands before the next period
        if state == S["idle"] and now - last_perf > 5:
            last_perf = now
            gc.collect()
    if w.reader is not None:
        w.reader.close()
    ring.close()
    ctx.destroy(linger=0)
