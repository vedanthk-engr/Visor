"""Mission Control for a run that this process owns (``scripts/run_real.py --app``): the app watches and can stop it.

The hardware runner keeps its own loop: backend, safety layer and agent live in one process, and nothing in the app can
command the arm except the E-STOP, which goes straight to :class:`visor.hw.safety_real.RealSafety`. Bus messages are
turned into the same stream the twin runtime produces, so every workspace and the replay work unchanged. Body poses come
from the measured joints through the twin's kinematics; cubes and bins are drawn where the robot believes they are.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from visor.app.gateway import Gateway, StreamRecorder, pack_state
from visor.runtime import wire
from visor.runtime.ring import STATE, STATES
from visor.telemetry import schema as S


class _Ring:
    def __init__(self):
        self.rec = None

    def latest(self):
        return self.rec


class _Sup:
    """Stands in for the process supervisor: there is nothing to supervise."""
    restarts: dict = {}

    def __init__(self):
        self.ring = _Ring()

    def alive(self) -> dict:
        return dict(robot=True)

    def watch(self) -> list:
        return []


class ExternalGateway(Gateway):
    def __init__(self, cfg: dict, wm_path: str | None, root: Path, bus, safety=None):
        from visor.runtime.mirror import Mirror
        super().__init__(cfg, wm_path, root, supervisor=_Sup())
        self.bus, self.safety = bus, safety
        self.station = None                  # visor.app.station.Station: this window may also start and stop the arm
        self.guard = None                    # visor.safety.guard.SafetyGuard of the run (zone, stop devices, profile)
        self.sc = Mirror().scene
        self.r = np.zeros((), STATE)
        self.n = 0
        self._scene_lock = threading.Lock()  # state, pictures and decisions come from threads of their own (visor/telemetry/live.py)
        self._last_tick = time.perf_counter()
        self.status.update(external=True, state="idle", message="waiting for the robot program")

    def _exposure_locked(self, camera: str):
        import yaml
        p = self.root / str(self.cfg.get("hw", {}).get("cameras", "calib/cameras.yaml"))
        try:
            return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get(camera, {}).get("exposure_locked")
        except (OSError, AttributeError, yaml.YAMLError):
            return None

    def start(self, loop) -> None:
        self.loop = loop
        self.bus.subscribe(self.on_msg)

    def close(self) -> None:
        self.bus.unsubscribe(self.on_msg)
        self._end_recording()

    # ------------------------------------------------------------------ session (called by the runner)
    def begin(self, run_id: str, source: str, seed: int, mode: str, tag: str) -> None:
        self._end_recording()
        self.rec = StreamRecorder(self.root, run_id, dict(run_id=run_id, source=source, condition=tag, seed=seed, mode=mode,
                                                          disturb="", started=time.time(), checkpoint=None,
                                                          camera_mode=self.status.get("camera_mode"),
                                                          pack=self.status.get("packs", {}).get(self.status.get("camera_mode"), {}).get("name")))
        self.push_status(state="running", source=source, condition=tag, seed=seed, mode=mode, run_id=run_id, message="",
                         success=None)

    def end(self, summary: dict) -> None:
        self.push_status(state="done", success=bool(summary["success"]),
                         message=f"{summary['cubes_correct']}/3 sorted in {summary['sim_time_s']:.0f} s")
        self._end_recording()

    def show(self, camera: str, jpeg: bytes, w: int, h: int) -> None:
        """A picture with its own drawings on it (placing the objects); the app adds no overlay."""
        self.frames[camera] = jpeg
        self._fcount[camera] = self._fcount.get(camera, 0) + 1
        now = time.time()
        self._cast(camera, wire.enc.encode(dict(type="frame", camera=camera, t=now, wall=now, seq=self.n, w=w, h=h, jpeg=jpeg,
                                                real=True)), frames=True)

    # ------------------------------------------------------------------ telemetry
    def on_msg(self, m) -> None:
        if isinstance(m, S.Frame):
            self.frames[m.camera] = m.jpeg
            self._fcount[m.camera] = self._fcount.get(m.camera, 0) + 1
            self._cast(m.camera, wire.enc.encode(dict(type="frame", camera=m.camera, t=m.t, wall=m.wall, seq=self.n,
                                                      w=m.w, h=m.h, jpeg=m.jpeg)), frames=True)
            return
        if isinstance(m, S.JointState):
            with self._scene_lock:
                self._state(m)
            return
        if isinstance(m, S.PerceptionState):
            with self._scene_lock:
                self._objects(m)
        raw = S.to_msgpack(m)
        k = wire.dec.decode(raw).get("type")
        if k in ("decision", "perception", "outcome", "wrist"):
            self.keep[k] = raw
        if k == "decision":
            self.lat.append(m.latency_ms)
        if k == "mode_fallback" and self.rig is not None:
            self._set_mode("overhead_only", fallback=dict(reason=m.reason, age_ms=m.age_ms, run_id=self.status["run_id"]))
            self.keep.pop("wrist", None)
            self.push_status()
        self._cast(None, raw)

    def _objects(self, p) -> None:
        """Cubes and bins at the robot's belief (base frame -> table frame)."""
        sc = self.sc
        if len(p.base_pose) != 3:
            return
        x, y, a = p.base_pose
        c, s = np.cos(a), np.sin(a)
        w = lambda v: (x + c * v[0] - s * v[1], y + s * v[0] + c * v[1])
        sc.m.body_pos[sc.base_bid][:2] = [x, y]
        sc.m.body_quat[sc.base_bid] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        for i, q in enumerate(p.cubes):
            k = sc.cube_qadr[i]
            sc.d.qpos[k:k + 2] = w(q.pos)
            sc.d.qpos[k + 2] = q.pos[2]
            h = (q.yaw + a) / 2
            sc.d.qpos[k + 3:k + 7] = [np.cos(h), 0, 0, np.sin(h)]
            self.r["held"][i], self.r["sorted"][i] = q.held, q.sorted
        for i, b in enumerate(p.bins[:3]):
            sc.m.body_pos[sc.bin_bids[i], :2] = w(b)

    def _state(self, j) -> None:
        sc, r = self.sc, self.r
        sc.d.qpos[:6] = j.q
        mujoco.mj_kinematics(sc.m, sc.d)
        self.n += 1
        r["seq0"], r["t"], r["wall"], r["epoch"] = self.n, j.t, j.wall, 1
        r["qpos"], r["q"], r["qd"], r["ctrl"], r["load"] = sc.d.qpos, j.q, j.qd, j.q_cmd, j.load
        r["current"], r["temperature"], r["voltage"] = j.current, j.temperature, j.voltage
        bq = sc.m.body_quat[sc.base_bid]
        r["base"] = [*sc.m.body_pos[sc.base_bid][:2], 2 * np.arctan2(bq[3], bq[0])]
        r["bins"], r["mocap"] = sc.m.body_pos[sc.bin_bids][:, :2], sc.d.mocap_pos[:3]
        r["light"] = sc.m.light_diffuse[[sc.key_light, sc.fill_light]]
        r["xpos"][:], r["xquat"][:] = sc.d.xpos[: len(r["xpos"])], sc.d.xquat[: len(r["xquat"])]
        r["grasp"] = sc.d.site_xpos[sc.site_grasp]
        st = self.status["state"]
        r["state"], r["rtf"], r["speed"] = STATES.index(st if st in STATES else "idle"), 1.0, 1.0
        r["estops"] = self.safety.n_estops() if callable(getattr(self.safety, "n_estops", None)) else \
            int(getattr(self.safety, "n_estops", 0) or 0)
        self.sv.ring.rec = r
        self._cast("state", wire.enc.encode(dict(type="state", n=self.n, t=float(j.t), wall=float(j.wall), epoch=1,
                                                 b=pack_state(r))))
        now = time.perf_counter()
        if now - self._last_tick > 1.0:
            self._tick(now - self._last_tick)
            self._last_tick = now

    # ------------------------------------------------------------------ operator
    def command(self, b: dict) -> dict:
        if b.get("cmd") == "estop":
            if self.safety is not None:
                self.safety.estop(str(b.get("source", "app")))
            if self.station is not None:
                self.station.abort = "estop"
            self.push_status(state="estop", message="E-STOP (operator)")
            return dict(ok=True)
        if self.station is not None and b.get("cmd") in self.station.COMMANDS:
            return self.station.command(b)
        feed = getattr(self.station, "feed", None)
        if b.get("cmd") == "display" and feed is not None:        # pictures for the window only; the robot's own do not change
            feed.fps = float(np.clip(float(b.get("fps", 25)), 5, 30))
            feed.q = int(np.clip(int(b.get("quality", 70)), 30, 95))
            return dict(ok=True)
        return dict(ok=False, error="This run belongs to scripts/run_real.py. From here you can watch it and stop it.")
