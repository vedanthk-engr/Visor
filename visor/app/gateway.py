"""Fan-out between the runtime processes and the browsers: one pump thread, newest-state-wins per client, recording.

Backpressure rule: a slow client skips states and frames (it always gets the newest), never decisions or events, and
can never slow down another client or the runtime.
"""
from __future__ import annotations

import asyncio
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from visor.runtime import wire
from visor.runtime.ring import NBODY, NCON, STATES
from visor.runtime.supervisor import Supervisor
from visor.telemetry import schema as S

# layout of the packed float32 state (name, length); contacts come last and are cut to the ones in use
LAYOUT = [("q", 6), ("qd", 6), ("ctrl", 6), ("load", 6), ("current", 6), ("temperature", 6), ("voltage", 6),
          ("base", 3), ("bins", 6), ("mocap", 9), ("light", 6), ("grasp", 3), ("xpos", NBODY * 3), ("xquat", NBODY * 4),
          ("held", 3), ("sorted", 3), ("misc", 11), ("con", NCON * 7)]
MISC = ["state", "rtf", "speed", "starved", "collisions", "estops", "late_ms", "pause_ms", "npause", "done", "ncon"]


def layout() -> dict:
    o, out = 0, {}
    for k, n in LAYOUT:
        out[k] = [o, n]
        o += n
    return dict(fields=out, misc=MISC, states=list(STATES))


def pack_state(r) -> bytes:
    n = int(r["ncon"])
    parts = [np.asarray(r[k], np.float32).ravel() for k, _ in LAYOUT[:-2]]
    parts.append(np.array([r["state"], r["rtf"], r["speed"], r["starved"], r["collisions"], r["estops"], r["late_ms"],
                           r["pause_ms"], r["npause"], r["done"], n], np.float32))
    parts.append(r["con"][:n].ravel())
    return np.concatenate(parts).tobytes()


class Client:
    """One WebSocket: a slot for the newest state / frame per camera and a bounded queue for events."""

    def __init__(self):
        self.ready = asyncio.Event()
        self.latest: dict = {}
        self.events: deque = deque(maxlen=2000)
        self.sent, self.skipped = 0, 0

    def offer(self, key: str | None, data: bytes) -> None:
        """Called on the event loop."""
        if key is None:
            self.events.append(data)
        else:
            self.skipped += key in self.latest
            self.latest[key] = data
        self.ready.set()

    async def pop(self) -> list[bytes]:
        await self.ready.wait()
        self.ready.clear()
        out = list(self.events)
        self.events.clear()
        out += self.latest.values()
        self.latest.clear()
        self.sent += len(out)
        return out


class StreamRecorder:
    """``logs/<run>/stream.bin``: the wire messages themselves, length-prefixed (states 20 Hz, frames 5 Hz, all events)."""

    def __init__(self, root: Path, run_id: str, meta: dict):
        self.dir = root / "logs" / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "stream.bin", "wb", buffering=1 << 20)
        self.next: dict = {}
        self.lock = threading.Lock()
        self.write(wire.enc.encode(dict(type="meta", layout=layout(), **meta)))

    def write(self, b: bytes) -> None:
        with self.lock:
            if not self.f.closed:
                self.f.write(struct.pack("<I", len(b)) + b)

    def offer(self, key: str | None, data: bytes) -> None:
        if key is not None:
            now = time.time()
            if now < self.next.get(key, 0):
                return
            self.next[key] = now + (0.045 if key == "state" else 0.2)
        self.write(data)

    def close(self) -> None:
        with self.lock:
            self.f.close()


class Gateway:
    def __init__(self, cfg: dict, wm_path: str | None, root: Path, supervisor=None):
        self.cfg, self.root, self.wm_path = cfg, root, wm_path
        self.sv = supervisor or Supervisor(cfg, wm_path, str(root))
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[Client] = set()
        self.fclients: set[Client] = set()
        self.frames: dict = {}                       # newest JPEG per camera (MJPEG fallback)
        self.scene: dict | None = None
        self.keep: dict = {}                         # newest decision / perception / ... for clients that join late
        self.status = dict(state="booting", source="sim", condition="combined", seed=None, mode="full", run_id="",
                           message="starting the runtime", stepping=False, autoplay=False, speed=1.0, success=None)
        self.perf: dict = {}
        self.ready: set = set()
        self.rec: StreamRecorder | None = None
        self.lat: deque = deque(maxlen=200)
        self.stop = threading.Event()
        self._auto_at: float | None = None
        self._fcount: dict = {}
        self._fseq: dict = {}                        # last frame number per camera, to count lost frames
        self._fdrop: dict = {}
        self._fdelay: dict = {}                      # ms from taking a picture to its arrival here
        self.rig = None
        if cfg.get("camera_mode"):
            self._set_mode(cfg["camera_mode"])
            self.status["packs"] = self._packs()
        self.th: threading.Thread | None = None

    # ------------------------------------------------------------------ camera mode
    def _set_mode(self, mode: str, **kw) -> None:
        from visor.cameras import CameraRig
        self.rig = CameraRig(mode)
        cams = self.rig.describe()
        for c in cams:
            lock = self._exposure_locked(c["camera"])
            if lock is not None:
                c["exposure_locked"] = lock
        self.status.update(camera_mode=mode, cameras=cams, **kw)
        for c in list(self.frames):
            if not self.rig.has(c):
                self.frames.pop(c)

    def _exposure_locked(self, camera: str) -> bool | None:
        return True                                  # the simulated sensor keeps its exposure within an episode

    def _packs(self) -> dict:
        """Model set of every mode, or why it cannot be used."""
        from visor.cameras import MODES
        from visor.modes import find_pack
        out = {}
        for m in MODES:
            try:
                p = find_pack(self.cfg, m)
                out[m] = dict(name=p.name, files=sorted(p.manifest.get("files", {})), inputs=p.manifest.get("inputs", []),
                              created=p.manifest.get("created", ""))
            except Exception as e:
                out[m] = dict(error=str(e))
        return out

    def _choose_mode(self, mode: str) -> dict:
        from visor.cameras import MODES
        if self.rig is None or mode not in MODES:
            return dict(ok=False, error=f"Unknown camera mode {mode!r}.")
        if self.status["state"] in ("running", "paused", "starting"):
            return dict(ok=False, error="The camera mode changes between episodes. Stop the episode first.")
        if "error" in self.status["packs"].get(mode, {}):
            return dict(ok=False, error="No usable models for this mode: " + self.status["packs"][mode]["error"])
        self._set_mode(mode, fallback=None)
        self.sv.send("render", cmd="cameras", active=self.rig.active)
        self.push_status()
        return dict(ok=True)

    # ------------------------------------------------------------------ lifecycle
    def start(self, loop) -> None:
        self.loop = loop
        self.sv.start()
        self.th = threading.Thread(target=self._pump, daemon=True, name="gateway-pump")
        self.th.start()

    def close(self) -> None:
        self.stop.set()
        if self.th is not None:
            self.th.join(1.0)
        if self.rec:
            self.rec.close()
        self.sv.close()

    # ------------------------------------------------------------------ pump thread
    def _cast(self, key: str | None, data: bytes, frames: bool = False) -> None:
        rec = self.rec
        if rec is not None:
            rec.offer(key, data)
        cl = self.fclients if frames else self.clients
        if cl and self.loop is not None:
            self.loop.call_soon_threadsafe(lambda: [c.offer(key, data) for c in tuple(cl)])

    def emit(self, msg: dict, key: str | None = None) -> None:
        self._cast(key, wire.enc.encode(msg))

    def push_status(self, **kw) -> None:
        self.status.update(kw)
        self.emit(dict(type="status", status=self.status, perf=self.perf))

    def _pump(self) -> None:
        import zmq
        sv = self.sv
        ev = wire.sub(sv.ctx, [sv.ports["world_ev"], sv.ports["planner_ev"]], hwm=5000)
        fr = wire.sub(sv.ctx, sv.ports["frames"], hwm=8)
        nxt, last, tick = time.perf_counter(), 0, time.perf_counter()
        while not self.stop.is_set():
            now = time.perf_counter()
            busy = False
            while True:                               # events keep their original bytes
                try:
                    raw = ev.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                busy = True
                self._on_event(raw)
            for m in wire.drain(fr):
                busy = True
                if m.get("type") == "frame":
                    self.frames[m["camera"]] = m["jpeg"]
                    real = dict(real=bool(m.get("real")), error=m.get("error", "")) if self.status["source"] == "arm" else None
                    shown = self.status.setdefault("live_cameras", {})
                    if shown.get(m["camera"]) != real:           # physical picture or the twin's: the app labels it
                        self.status["live_cameras"] = {**shown, m["camera"]: real}
                        self.push_status()
                    k, n = m["camera"], int(m.get("n", 0))
                    self._fcount[k] = self._fcount.get(k, 0) + 1
                    gap = n - self._fseq.get(k, n) - 1
                    self._fdrop[k] = self._fdrop.get(k, 0) + max(0, gap if gap < 1000 else 0)
                    self._fseq[k] = n
                    if m.get("wall"):
                        self._fdelay.setdefault(k, deque(maxlen=30)).append(1000 * (time.time() - m["wall"]))
                    self._cast(m["camera"], wire.enc.encode(m), frames=True)
                elif m.get("type") == "proc":
                    self._proc(m)
            if now >= nxt:
                nxt = max(nxt + 1 / 60, now - 0.01)
                r = sv.ring.latest()
                if r is not None and int(r["seq0"]) != last:
                    last = int(r["seq0"])
                    self._cast("state", wire.enc.encode(dict(type="state", n=last, t=float(r["t"]),
                                                             wall=float(r["wall"]), epoch=int(r["epoch"]),
                                                             b=pack_state(r))))
            if now - tick > 1.0:
                self._tick(now - tick)
                tick = now
            if not busy:
                time.sleep(0.001)

    def _proc(self, m: dict) -> None:
        if m["status"] == "ready":
            if m["name"] in self.ready and self.status["state"] != "booting":
                return                                # heartbeat, nothing new
            self.ready.add(m["name"])
            if self.sv.ring.latest() is not None:     # its one-off "ready" can precede our subscription; state cannot lie
                self.ready.add("world")
            if self.status["state"] == "booting" and {"world", "planner"} <= self.ready:
                self.status.update(state="idle", message="ready")
        self.push_status()

    def _on_event(self, raw: bytes) -> None:
        m = wire.dec.decode(raw)
        k = m.get("type")
        if k == "proc":
            self._proc(m)
            return
        if k == "session":
            self._session(m)
            return
        if k == "arm":                               # link to the physical arm; goes out with the status
            old = self.status.get("arm") or {}
            self.status["arm"] = {x: v for x, v in m.items() if x != "type"} if self.status["source"] == "arm" else None
            if self.status["arm"] and any(old.get(x) != m.get(x) for x in ("ok", "torque", "error", "warning")):
                self.push_status()
            return
        if k == "scene":
            self.scene = m
        if k in ("decision", "perception", "outcome", "scene", "wrist"):
            self.keep[k] = raw
        self._cast(None, raw)
        if k == "mode_fallback" and self.rig is not None:
            self._set_mode("overhead_only", fallback=dict(reason=m.get("reason", ""), age_ms=m.get("age_ms", 0), wall=m.get("wall"),
                                                          run_id=self.status["run_id"]))
            self.keep.pop("wrist", None)
            self.sv.send("render", cmd="cameras", active=self.rig.active)
            self.push_status()
        if k == "decision":
            self.lat.append(m.get("latency_ms", 0.0))
            if self.status["stepping"]:
                self.sv.send("world", cmd="pause")
                self.push_status(state="paused", stepping=False)
        if k == "marker" and m.get("kind") == "estop":
            self.push_status(state="estop", message=self._stopped(m.get("label", "")))

    def _stopped(self, by: str) -> str:
        return f"E-STOP ({by})" if self.status["source"] != "arm" else "Planner stopped. The app does not drive the arm: use its power switch."

    def _session(self, m: dict) -> None:
        st = m["state"]
        if st == "idle":                              # the planner (re)started
            return
        if self.status["state"] == "estop" and st in ("stopped", "error", "done"):
            self._end_recording()
            return
        if m.get("run_id") and m["run_id"] != self.status["run_id"]:
            return
        if st == "stopped" and self.status["state"] == "starting":
            return                                    # the previous episode ended because a new one was started
        self.status.update({k: v for k, v in m.items() if k != "type"})
        if st in ("done", "stopped", "error"):
            self._end_recording()
            if st == "done" and self.status["autoplay"]:
                self._auto_at = time.perf_counter() + 3.0
        self.push_status()

    def _end_recording(self) -> None:
        r, self.rec = self.rec, None
        if r is not None:
            r.close()

    def _tick(self, dt: float) -> None:
        for n in self.sv.watch():
            self.ready.discard(n)
            self.emit(dict(type="marker", kind="process_restart", label=n, wall=time.time()))
            if n == "planner" and self.status["state"] in ("running", "starting", "paused"):
                self.sv.send("world", cmd="finish")
                self.status.update(state="error", message="The planner process crashed. The arm is holding; "
                                                          "the planner has been restarted.")
                self._end_recording()
            if n == "world":
                self.status.update(arm=None, state="error", message="The world process crashed and has been restarted.")
            if n == "render" and self.rig is not None:
                self.sv.send("render", cmd="cameras", active=self.rig.active)
            if n == "render" and self.scene is not None:
                self.sv.send("render", cmd="scene", **{k: v for k, v in self.scene.items() if k != "type"})
        if self._auto_at is not None and time.perf_counter() >= self._auto_at:
            self._auto_at = None
            if self.status["autoplay"] and self.status["state"] == "done":
                self.command(dict(cmd="start", source=self.status["source"], condition=self.status["condition"],
                                  mode=self.status["mode"]))
        lat = list(self.lat)
        r = self.sv.ring.latest()
        self.perf = dict(
            camera_fps={c: round(n / max(dt, 1e-3), 1) for c, n in self._fcount.items()}
            | ({c: 0.0 for c in self.rig.active if c not in self._fcount} if self.rig else {}),
            camera_dropped=dict(self._fdrop),
            camera_delay_ms={k: round(float(np.median(v)), 1) for k, v in self._fdelay.items() if v},
            rtf=round(float(r["rtf"]), 3) if r is not None else None,
            latency_mean=round(float(np.mean(lat)), 1) if lat else None,
            latency_p95=round(float(np.percentile(lat, 95)), 1) if lat else None,
            clients=len(self.clients), procs=self.sv.alive(), restarts=dict(self.sv.restarts),
            skipped=sum(c.skipped for c in self.clients | self.fclients))
        self._fcount = {}
        self.emit(dict(type="status", status=self.status, perf=self.perf))

    # ------------------------------------------------------------------ operator commands
    def hello(self) -> list[bytes]:
        return [wire.enc.encode(dict(type="hello", layout=layout(), status=self.status, perf=self.perf)),
                *self.keep.values()]

    def command(self, b: dict) -> dict:
        c = b.get("cmd")
        st = self.status["state"]
        if c == "start":
            return self._start(b)
        if c == "estop":                              # first the world (stops the arm), then everything else
            self.sv.send("world", cmd="estop", source=str(b.get("source", "app")))
            self.sv.send("planner", cmd="stop")
            self._auto_at = None
            self.push_status(state="estop", autoplay=False, stepping=False, message=self._stopped("operator"))
        elif c == "pause":
            if st != "running":
                return dict(ok=False, error="Nothing is running.")
            self.sv.send("world", cmd="pause")
            self.push_status(state="paused")
        elif c == "resume":
            if st != "paused":
                return dict(ok=False, error="The session is not paused.")
            self.sv.send("world", cmd="resume")
            self.push_status(state="running", stepping=False)
        elif c == "step":
            if st != "paused":
                return dict(ok=False, error="Pause first, then step one decision at a time.")
            self.status["stepping"] = True
            self.sv.send("world", cmd="resume")
            self.push_status(state="running")
        elif c == "stop":
            self.status["autoplay"] = False
            self._auto_at = None
            self.sv.send("planner", cmd="stop")
            self.sv.send("world", cmd="resume")
            self.sv.send("world", cmd="finish")
        elif c == "speed":
            v = float(np.clip(float(b.get("value", 1.0)), 0.1, 4.0))
            self.sv.send("world", cmd="speed", value=v)
            self.push_status(speed=v)
        elif c == "display":                          # pictures for the browsers only; the robot's own looks do not change
            self.sv.send("render", cmd="fps", value=float(np.clip(float(b.get("fps", 30)), 5, 30)))
            self.sv.send("render", cmd="quality", value=int(np.clip(int(b.get("quality", 80)), 30, 95)))
        elif c == "autoplay":
            self.push_status(autoplay=bool(b.get("value")))
        elif c == "disturb":
            from visor.sim.disturb import TYPES
            if b.get("kind") not in TYPES:
                return dict(ok=False, error=f"Unknown disturbance {b.get('kind')!r}.")
            if st != "running":
                return dict(ok=False, error="Start an episode first.")
            self.sv.send("world", cmd="disturb", kind=b["kind"])
        elif c == "camera_mode":
            return self._choose_mode(str(b.get("value", "")))
        elif c == "wrist_fault":                      # demo of the automatic fallback
            if self.status.get("camera_mode") != "overhead_wrist" or st != "running":
                return dict(ok=False, error="This needs a running episode in Overhead + Wrist mode.")
            kind = b.get("kind", "drop")
            if kind not in ("drop", "freeze"):
                return dict(ok=False, error=f"Unknown camera fault {kind!r}.")
            self.sv.send("render", cmd="wrist_fault", kind=kind)
            self.sv.send("planner", cmd="wrist_fault", kind=kind)
        elif c == "wrist_plug":                       # simulated cable of the wrist camera (Hardware workspace)
            if self.rig is None or self.status.get("source") == "real":
                return dict(ok=False, error="Only the simulated wrist camera can be unplugged here.")
            out = not bool(b.get("value"))
            self.push_status(wrist_unplugged=out)
            if out and st in ("running", "paused") and self.status.get("camera_mode") == "overhead_wrist":
                self.sv.send("render", cmd="wrist_fault", kind="drop")
                self.sv.send("planner", cmd="wrist_fault", kind="drop")
        elif c == "approve":
            return dict(ok=False, error="Real-arm approval is handled by scripts/run_real.py, which owns the arm.")
        elif c == "_crash_planner":                   # crash-isolation test hook
            self.sv.send("planner", cmd="crash")
        else:
            return dict(ok=False, error=f"Unknown command {c!r}.")
        return dict(ok=True)

    def _start(self, b: dict) -> dict:
        source = b.get("source", "sim")
        if source == "real":
            return dict(ok=False, error="The real arm starts only from scripts/run_real.py --real (typed confirmation, "
                                        "shadow mode first). Use the twin or the Mock rig here.")
        if source not in ("sim", "mock", "arm"):
            return dict(ok=False, error=f"Unknown source {source!r}.")
        if self.status["state"] == "booting" or "planner" not in self.ready:
            return dict(ok=False, error="The planner is still starting. Try again in a few seconds.")
        seed = b.get("seed")
        try:
            seed = int(seed) if seed not in (None, "", "random") else 600000 + int(time.time() * 7) % 10000
        except (TypeError, ValueError):
            return dict(ok=False, error="The seed must be a whole number.")
        if 980000 <= seed < 990000 and not (self.root / "results" / "v3" / "summary.json").exists():
            return dict(ok=False, error="Seeds 980000 to 989999 are the frozen v3 test scenes. They stay unseen until "
                                        "the final evaluation.")
        if self.rig is not None and seed >= 995000 and not (self.root / "results" / "v4" / "summary.json").exists():
            return dict(ok=False, error="Seeds from 995000 are the frozen v4 test scenes. They stay unseen until the final evaluation.")
        mode, cond = b.get("mode", "full"), b.get("condition", "combined")
        from visor.sim.randomize import CONDITIONS
        if mode not in ("full", "scripted", "random") or cond not in CONDITIONS:
            return dict(ok=False, error="Unknown mode or condition.")
        if b.get("camera_mode") and b["camera_mode"] != self.status.get("camera_mode"):
            if st_busy := self.status["state"] in ("running", "paused"):
                self.sv.send("planner", cmd="stop")
            state, self.status["state"] = self.status["state"], "idle" if st_busy else self.status["state"]
            r = self._choose_mode(b["camera_mode"])
            self.status["state"] = state
            if not r["ok"]:
                return r
        cam_mode = self.status.get("camera_mode")
        if cam_mode == "overhead_wrist" and self.status.get("wrist_unplugged"):
            return dict(ok=False, error="The wrist camera sends no pictures. Plug it in, or switch to Overhead only.")
        if source == "arm" and not (self.status["source"] == "arm" and self.status.get("arm")):     # else already connected
            from visor.hw.arm_reader import ArmError, probe
            hw = self.cfg.get("hw") or {}
            try:
                self.status["arm"] = probe(hw.get("port"), hw.get("robot_id", "visor_so101"))
            except ArmError as e:
                return dict(ok=False, error=str(e))
            except Exception as e:
                return dict(ok=False, error=f"The arm cannot be read ({type(e).__name__}: {e}).")
        elif source != "arm":
            self.status["arm"] = None
        self._auto_at = None
        self._end_recording()
        ver = "v5" if cam_mode else "v3"
        run_id = time.strftime(f"{ver}_%Y%m%d_%H%M%S") + f"_{source}_{cond}_{seed}"
        self.keep.clear()
        self.lat.clear()
        self.rec = StreamRecorder(self.root, run_id, dict(
            run_id=run_id, source=source, condition=cond, seed=seed, mode=mode, disturb=b.get("disturb", ""),
            started=time.time(), checkpoint=Path(self.wm_path).name if self.wm_path else None,
            camera_mode=cam_mode, camera_opposite=bool((self.status.get("arm") or {}).get("camera_opposite")), pack=self.status.get("packs", {}).get(cam_mode, {}).get("name")))
        speed = float(b.get("speed") or self.status["speed"])
        self.push_status(state="starting", source=source, condition=cond, seed=seed, mode=mode, run_id=run_id,
                         speed=speed, stepping=False, message="", success=None,
                         autoplay=bool(b.get("autoplay", self.status["autoplay"])))
        self.sv.send("world", cmd="speed", value=speed)
        self.sv.send("planner", cmd="start", seed=seed, condition=cond, mode=mode, source=source, run_id=run_id,
                     camera_mode=cam_mode, disturb=b.get("disturb", ""), gaps_level=float(b.get("gaps_level", 1.0)))
        return dict(ok=True, run_id=run_id, seed=seed)

    def publish(self, msg) -> None:
        """Schema message from inside the gateway process (calibration results etc.)."""
        msg.wall = msg.wall or time.time()
        self._cast(None, S.to_msgpack(msg))
