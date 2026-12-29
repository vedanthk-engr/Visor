"""Robot station: the physical arm (or the Mock rig) worked from Mission Control.

``scripts/robot_station.py`` owns the arm, the cameras and the trained models and runs :meth:`Station.loop` in its main
thread. The window only asks: *start* (with the operator's confirmation), *stop*, *E-stop*, *workspace is clear*, *trials*,
*pre-flight*, *fit the camera to the light*.

    checking   pre-flight (reads only)
    placing    torque OFF. The overhead picture is measured live; Start is possible when the scene is fine.
    countdown  3 s hands-off time; the scene is measured once more, otherwise back to placing.
    running    torque ON: the trained world model sorts the cubes, every command goes through RealSafety and the guard.
    parking    the arm folds down the way it came up, then torque OFF.
    scoring    trials only: the operator confirms the automatic score (arm limp).

Gates are checked here, not in the window: confirmation word, scene, 12 V supply, live camera and servo bus, and 3 clean slow
runs before any faster speed. Lost camera: the arm holds until pictures come back. Lost servo bus: the run ends.
Overloaded joint: the arm rests a moment and goes on, three times at most."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HANDS_OFF_S = 3.0
T0 = time.time()                            # set by scripts/robot_station.py when it begins
SPEEDS = dict(slow=("Slow", True, "trial"), medium=("Medium", False, "medium"), full=("Full", False, "trial"))      # label, 30 %, profile
MIN_VOLT = 9.5
LOAD_REST_S, LOAD_TRIES = 0.5, 3            # an overloaded joint rests this long; the run ends at the next overload after so many
STALE_BUS_S, STALE_CAM_S, CAM_WAIT_S = 1.0, 1.0, 20.0
BUS_LATE_S, BUS_WAIT_S = 0.4, 4.0           # no servo answer for so long: send nothing new; still none: the run ends
TEXT = dict(estop="E-STOP. The arm is limp. Clear the table, then start again.", hard_stop="The safety layer stopped the arm. See Safety.",
            stop="Stopped. The arm is limp.", bus="The arm stopped answering. Check the 12 V supply and the USB cable.",
            load="The arm was blocked again and again. Look what is in its way, then start again.",
            camera="The overhead camera sends no pictures. Check its cable.")


class Abort(Exception):
    """The run ends now: ``why`` is a key of TEXT."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


class Leave(Exception):
    """The operator leaves the trial session (or the program ends) while a question is open."""


class Station:
    def __init__(self, be, gw, bus, cfg: dict, wm, fallback, calib_dir, out_dir, source: str = "real", check=None, down: bool = True,
                 seed: int = 940000, unlock=None, relocate=None, packs: dict | None = None, wrist=None, config: str = "config.yaml"):
        self.be, self.gw, self.bus, self.cfg, self.wm, self.fallback = be, gw, bus, cfg, wm, fallback
        self.calib_dir, self.out_dir, self.source, self.check, self.down = Path(calib_dir), Path(out_dir), source, check, down
        self.seed, self.unlock, self.relocate = seed, unlock, relocate      # unlock: (read, record, n) of scripts/run_real.py
        self.packs, self.wrist, self.config = packs or {}, wrist, config
        self.pace = source == "mock" and not os.environ.get("VISOR_FAST")   # an audience sees the Mock rig at the clock's speed
        self.req: dict | None = None         # a start waiting for its countdown
        self.job: dict | None = None         # anything else asked for while placing
        self.abort = ""                      # set from the server thread, read by the control thread at every step
        self.loose = False                   # the table top or the lamp was changed on purpose (button in the window)
        self.trial_loose = False             # the same, because this trial asks for it
        self.trial: dict | None = None       # the trial being placed / run, for the window
        self.leaving = False
        self.request: dict | None = None     # what the launcher has to do after this program (engine switch, tool)
        self.guard = self.live = None
        self.quit = threading.Event()
        self.last_preflight: dict | None = None
        self.light = ""
        self._light_t, self._lit_t = None, 0.0       # since when the light is another one, when the camera was last fitted by itself
        self._head_start = False
        self._blocked = self._late = 0       # overloads in this run, holds because a command came late
        self._pushed: dict = {}
        self._tried = self._shown = self._wrist_t = 0.0
        self._pf_done = threading.Event()
        self._raw_step = be.step
        be.step = self._step
        self.feed = None
        if be.world is None:                 # physical arm: the window hears from it all the time, whatever the planner does
            from visor.telemetry.live import LiveFeed
            self.feed = be.feed = LiveFeed(be, bus).start()
        gw.station = self
        self.tally = self._tally()
        gw.push_status(source=source, state="idle", message="", drive="slow", camera_opposite=bool(getattr(be, "camera_opposite", False)))
        self.push("checking", hint="checking the rig")
        print(f"[station] connected {time.time() - T0:.1f} s after the program was told to")

    # ------------------------------------------------------------------ what the window shows
    def push(self, phase: str, state: str | None = None, message: str | None = None, **kw) -> None:
        u = self.unlock[0](self.calib_dir)
        ok = bool(u.get("unlocked")) and self.cfg["camera_mode"] == "overhead_only"      # two cameras have never driven this arm
        ok = ok or bool(self.cfg.get("hw", {}).get("station_all_speeds", False))      # the operator's override in config.yaml
        pf = self.last_preflight
        st = dict(phase=phase, ready=False, hint="", clean=min(int(u.get("clean_slow_episodes", 0)), self.unlock[2]), need=self.unlock[2],
                  speeds=[dict(id=k, label=v[0], ok=(ok or v[1] or self.source == "mock")) for k, v in SPEEDS.items()], loose=self.loose or self.trial_loose, light=self.light,
                  trial=self.trial, tally=self.tally, override=False, wrist_view=self.wrist is not None and self.wrist.ok,
                  preflight=None if pf is None else dict(verdict=pf["verdict"], bad=[dict(name=c["name"], level=c["level"], value=str(c["value"])) for c in pf["checks"] if c["level"] != "pass"]))
        st.update(kw)
        top = {k: v for k, v in dict(state=state, message=message).items() if v is not None}
        if st == self._pushed and not top:
            return
        self._pushed = st
        self.gw.push_status(station=st, **top)

    def _tally(self) -> dict:
        """Today's free runs on this rig."""
        n = ok = cubes = 0
        for p in self.out_dir.glob(f"{time.strftime('%Y%m%d')}_*_{self.source}_*.json"):
            try:
                for e in json.loads(p.read_text(encoding="utf-8"))["episodes"]:
                    n, ok, cubes = n + 1, ok + bool(e.get("success")), cubes + int(e.get("cubes_correct") or 0)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return dict(runs=n, success=ok, cubes=cubes)

    # ------------------------------------------------------------------ commands (server thread)
    COMMANDS = ("start", "stop", "surface", "fit_light", "trials", "leave_trials")

    def command(self, b: dict) -> dict:
        no = lambda e: dict(ok=False, error=e)
        c, p = b["cmd"], self._pushed
        phase = p.get("phase")
        if c == "stop":
            if phase not in ("countdown", "running", "parking"):
                return no("The arm is not running.")
            self.abort = self.abort or "stop"
            return dict(ok=True)
        if c == "leave_trials":
            if self.trial is None or phase != "placing":
                return no("Finish or stop this trial first." if self.trial else "No trial session is open.")
            self.leaving = True
            return dict(ok=True)
        if phase != "placing" or self.req is not None or self.job is not None:
            return no("The arm is busy. Stop it or wait until it is folded down.")
        if c == "surface":
            self.loose = bool(b.get("value"))
            return dict(ok=True) if self.loose or not self.trial_loose else no("This trial has a changed table or light: it stays on until the trial is over.")
        if c == "fit_light":
            if self.check is None:
                return no("The Mock rig has no lamp to fit to.")
            if self.trial is not None and self.trial["condition"] in ("surface", "combined"):
                return no("The colours are fitted to the wooden table. Do it before the other table top lies there.")
            self.job = dict(kind="light")
            return dict(ok=True)
        if c == "trials":
            if self.trial is not None:
                return no("A trial session is open already.")
            if not self._speed(b.get("speed", "slow"))["ok"]:
                return no(self._locked(b["speed"]))
            self.job = dict(b, kind="trials")
            return dict(ok=True)
        if b.get("confirm") != "MOVE":
            return no("Confirm in the start dialog that the arm may move.")
        speed = self.trial["speed"] if self.trial else b.get("speed", "slow")
        if speed not in SPEEDS:
            return no("Unknown speed.")
        if not self._speed(speed)["ok"]:
            return no(self._locked(speed))
        over = str(b.get("override") or "").strip()
        if not p["ready"] and not (over and p["override"]):
            return no(f"Not ready: {p['hint']}.")
        self.abort = ""
        self.req = dict(speed=speed, t=time.time(), override=over if not p["ready"] else "")
        return dict(ok=True)

    def _speed(self, k: str) -> dict:
        return next((s for s in self._pushed["speeds"] if s["id"] == k), dict(ok=False, label="?"))

    def _locked(self, k: str) -> str:
        if self.cfg["camera_mode"] != "overhead_only":
            return "With both cameras the real arm runs at slow speed only."
        return f"{self._speed(k)['label']} speed is locked: {self._pushed['clean']} of {self._pushed['need']} clean slow runs in a row."

    def leave(self, request: dict) -> dict:
        """The launcher takes over: another engine, a calibration tool, or the end. Never in the middle of a run."""
        if request.get("kind") != "quit" and self._pushed.get("phase") not in ("placing", "checking"):
            return dict(ok=False, error="The arm is busy. Stop it or wait until it is folded down.")
        self.request = request
        self.abort = self.abort or "stop"
        self.quit.set()
        return dict(ok=True)

    def preflight(self, timeout: float = 60.0) -> dict:
        """Pre-flight on the connected rig, asked for by the window (server worker thread)."""
        if self._pushed.get("phase") != "placing" or self.job is not None or self.req is not None:
            return dict(verdict="error", checks=[], error="The arm is busy. Stop it or wait until it is folded down.")
        self._pf_done.clear()
        self.job = dict(kind="preflight")
        return self.last_preflight if self._pf_done.wait(timeout) else dict(verdict="error", checks=[], error="The pre-flight did not finish.")

    # ------------------------------------------------------------------ every control step
    def _why(self) -> str:
        if self.abort:
            return self.abort
        s = self.be.safety.state
        if s == "estop" or (self.guard is not None and self.guard.stop.latched):
            return "estop"
        return "hard_stop" if s == "stopped" else ""

    def _bus_age(self) -> float:
        return 0.0 if self.be.world is not None else time.time() - float(self.be.robot.read_state().t)

    def _cam_age(self) -> float:
        """Seconds without a new overhead picture (a frozen driver repeats the same one)."""
        if self.be.world is not None:
            return 0.0
        now, h = time.time(), self.be.camera.heartbeat()
        try:
            t = float(self.be.camera.read().t)
        except Exception:
            return 99.0
        return max(now - t, now - h - 2.0 if h is not None else 99.0)

    def _answer(self) -> None:
        """The servos are read by a thread of their own. If it is late, no new target is sent: the arm stays at the last one, one
        small step away. A busy laptop catches up within a second or two; a pulled cable does not."""
        if self._bus_age() < BUS_LATE_S:
            return
        t0 = time.time()
        while (age := self._bus_age()) >= 0.2:
            if why := self._why():
                raise Abort(why)
            if age > BUS_WAIT_S:
                raise Abort("bus")
            time.sleep(0.01)
        self.be.safety.last_cmd_t = self.be.safety.clock()    # this pause was meant: no watchdog hold
        print(f"[station] the servo readings were late: waited {time.time() - t0:.1f} s, then went on")

    def _eyes(self) -> None:
        """Never move on an old picture: hold until the camera is back."""
        if self._cam_age() < STALE_CAM_S:
            return
        sf, t0 = self.be.safety, time.time()
        print("[station] overhead camera silent: the arm holds")
        sf.enter_hold()
        self.gw.push_status(message=TEXT["camera"] + " The arm holds.")
        while self._cam_age() >= STALE_CAM_S:
            if why := self._why():
                raise Abort(why)
            if self._bus_age() > BUS_WAIT_S:
                raise Abort("bus")
            if time.time() - t0 > CAM_WAIT_S:
                raise Abort("camera")
            if time.time() - max(t0, self._tried) > 4:       # a cable that was plugged in again needs a new connection
                self._tried = time.time()
                self._reconnect(self.be.camera)
            time.sleep(0.05)
        self.gw.push_status(message="")
        if self.guard is None or not self.guard.holding:
            sf.release_hold()

    def _rest(self) -> None:
        """The safety layer holds the arm because a joint pushed too hard. The hold itself takes the load away; then the run goes
        on from where the arm is (the planner looks again). Blocked again and again: the run ends."""
        sf, be, quiet = self.be.safety, self.be, 0.0
        if sf.state != "hold" or (self.guard is not None and self.guard.holding):
            return
        late = int(sf.counts.get("watchdog_hold", 0))
        if late > self._late and np.abs(be.robot.read_state().load).max() < 0.8 * sf.cfg.load_limit:
            self._late = late                                  # the planner was slow, nothing is in the way
            sf.release_hold()
            return
        self._blocked += 1
        if self._blocked > LOAD_TRIES:
            raise Abort("load")
        print(f"[station] the arm rests after an overload ({self._blocked} of {LOAD_TRIES})")
        self.gw.push_status(message="A joint met too much resistance. The arm rests a moment, then goes on.")
        for _ in range(100):
            if why := self._why():
                raise Abort(why)
            be.robot.wait_tick(be.dt)
            st = be._st = be.robot.read_state()
            quiet = quiet + be.dt if np.abs(st.load).max() < 0.8 * sf.cfg.load_limit else 0.0
            if quiet >= LOAD_REST_S:
                sf.release_hold()
                self.gw.push_status(message="")
                return
        raise Abort("load")

    def _step(self, target) -> dict:
        """The backend's step, but a stop ends the run instead of letting the planner go on without an arm."""
        drain = threading.current_thread().name == "early-look-drain"           # the control thread raises at its next step
        info = dict(collision=False)
        try:
            if why := self._why():
                raise Abort(why)
            if self.be.world is None:
                self._answer()
                self._eyes()
            self._rest()
            t0 = time.perf_counter()
            info = self._raw_step(target)
            if self.pace:
                time.sleep(max(0.0, self.be.dt - (time.perf_counter() - t0)))
            if why := self._why():
                raise Abort(why)
        except Abort as e:
            if not drain:
                raise
            if e.why in ("bus", "camera", "load"):
                self.abort = self.abort or e.why
        return info

    # ------------------------------------------------------------------ main loop (owns arm and cameras)
    def loop(self) -> None:
        from visor.app.station_trials import run_session
        try:
            if self.check is None:
                self._preflight()                              # with a live scene: as soon as the camera's position is measured (_place)
            while not self.quit.is_set():
                try:
                    job = self._place()
                    self.job = None
                    if job is None:
                        continue
                    if job["kind"] == "run":
                        self._run(job["speed"], job["scene"])
                    elif job["kind"] == "trials":
                        run_session(self, job)
                    elif job["kind"] == "preflight":
                        self._preflight()
                except Exception as e:                      # a planner or file error: say so, stay limp, go on
                    import traceback
                    traceback.print_exc()
                    self.req = self.job = self.trial = None
                    self._limp()
                    self.push("placing", state="error", message=f"{type(e).__name__}: {e}"[:200], hint="see the message")
                    self.quit.wait(1.0)
        finally:
            self.close()

    def _limp(self) -> None:
        """Torque off, whatever state the bus is in."""
        try:
            self.be.safety.stop(True, "station")
        except Exception as e:
            print(f"[station] torque off could not be sent: {e!r} (no 12 V: the arm is limp)")

    def close(self) -> None:
        self.quit.set()
        if self.live is not None:
            self.live.close(wait=False)
        self._limp()
        if self.feed is not None:
            self.feed.close()

    def _preflight(self, quiet: bool = False) -> None:
        from visor.hw import preflight as PF
        from visor.safety.guard import from_config
        if not quiet:
            self.push("checking", hint="checking the rig")
        guard = None
        try:
            if self.be.world is not None:
                self._lay_out()
            guard = from_config(self.be, self.cfg, self.calib_dir, "demo", start_devices=self.source == "real")
            res = dict(PF.run(self.be, self.cfg, self.calib_dir, guard=guard), backend=self.source, injected=None)
            PF.write(res, Path(PF.ROOT) / "results" / "v5" / "preflight")
        except Exception as e:
            res = dict(verdict="error", checks=[], error=repr(e), backend=self.source, mode=self.cfg["camera_mode"])
        finally:
            if guard is not None:
                guard.close()
            self.be.guard = None
        self.last_preflight = res
        self._pf_done.set()

    # ------------------------------------------------------------------ placing
    def _lay_out(self, scfg=None):
        """Mock rig: the 'operator' lays out the next scene, so that it is seen before the start."""
        from visor.control.primitives import PARK_Q
        self._next = scfg or self._scene(self.seed)
        self.be.guard = None
        self.be.reset_episode(self._next, PARK_Q)

    def _scene(self, seed: int):
        from visor.hw.camera_guard import sample_real
        from visor.sim.randomize import sample_scene
        from visor.sim.scene import make_reach_check
        return sample_real(seed, "standard") if self.down else sample_scene(seed, "standard", make_reach_check(self.be.world.scene) if self.be.world is not None else None)

    def _twin(self, r) -> None:
        """While placing, the twin shows the limp arm and the measured objects."""
        from visor.telemetry import schema as S
        st, f = self.be.robot.read_state(), lambda v: [round(float(x), 4) for x in v]
        self.be._st = st
        if self.feed is None:
            self.bus.publish(S.JointState(t=float(st.t), q=f(st.q), qd=f(st.qd), q_cmd=f(st.q), load=f(st.load), current=f(st.current),
                                          temperature=f(st.temperature), voltage=f(st.voltage)))
        if self.be.world is not None:
            c = self._next
            r, (x, y, w) = dict(cube_xy=np.asarray(c.cube_xy), bin_xy=np.asarray(c.bin_xy), cube_yaw=np.asarray(c.cube_yaw)), c.base
        elif r is None or not (np.isfinite(r["cube_xy"]).all() and np.isfinite(r["bin_xy"]).all()):
            return
        else:
            x, y, w = self.be.fixed_base
        c, s = np.cos(w), np.sin(w)
        base = lambda p: [round(float(c * (p[0] - x) + s * (p[1] - y)), 4), round(float(-s * (p[0] - x) + c * (p[1] - y)), 4)]
        self.bus.publish(S.PerceptionState(t=float(st.t), base_pose=[float(x), float(y), float(w)], bins=[base(b) for b in r["bin_xy"]],
                                           cubes=[S.CubeEstimate(pos=[*base(p), 0.0125], yaw=float(a - w)) for p, a in zip(r["cube_xy"], r["cube_yaw"])]))

    def show(self, s: dict | None = None) -> None:
        """The live overhead picture and the twin while nothing runs."""
        import cv2
        from visor.hw.placing import picture
        if self.be.world is None and getattr(self.be, "wrist", None) is not None and time.time() - self._wrist_t > 0.1:      # Overhead + Wrist
            self._wrist_t = time.time()
            try:
                w = self.be.wrist.read()
                if w is not None and time.time() - w.t < 2.0:
                    self.gw.show("wrist", cv2.imencode(".jpg", w.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(), w.rgb.shape[1], w.rgb.shape[0])
            except Exception:
                pass
        try:
            f = self.be.camera.read()
        except Exception:
            return
        key = (getattr(f, "seq", None), id(s["r"]) if s is not None else 0, s["msg"] if s is not None else "")
        if key[0] is not None and key == getattr(self, "_drawn", None) and self.be.world is None:
            self._twin(s["r"] if s is not None else None)
            return
        self._drawn, rgb = key, f.rgb
        img = picture(rgb, s) if s is not None else rgb[..., ::-1]
        self.gw.show("overhead", cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), img.shape[1], img.shape[0])
        self._twin(s["r"] if s is not None else None)

    def _hardware(self) -> str:
        """Is everything there? Reconnects what was unplugged (nothing moves, torque stays off)."""
        if self.be.world is not None:
            return ""
        bus, cam, now = self._bus_age(), self._cam_age(), time.time()
        why = ""
        if bus > STALE_BUS_S:
            why = "the arm does not answer: is the 12 V on and the USB cable in?"
        elif cam > 1.5:
            why = "the overhead camera sends no pictures: check its cable"
        elif float(np.min(self.be.robot.read_state().voltage)) < MIN_VOLT:
            why = "the arm has no 12 V power"
        if max(bus if bus > 6 else 0, cam if cam > 4 else 0) and now - self._tried > 6:
            self._reconnect(self.be.robot if bus > 6 else self.be.camera)
            self._tried = time.time()
        return why

    def _reconnect(self, dev) -> None:
        try:
            dev.disconnect()
        except Exception:
            pass
        name = "arm" if dev is self.be.robot else "overhead camera"
        try:
            dev.connect()
            print(f"[station] {name} connected again")
        except Exception as e:
            print(f"[station] {name} still not connected: {e!r}"[:200])

    def _place(self, target: dict | None = None):
        """Torque off until the operator asks for something. Free runs: any layout; trials: ``target`` (scene config)."""
        from visor.hw.placing import LiveScene, TargetCheck, reason
        self.be.guard = self.guard = None
        self.abort = ""
        if self.be.world is not None:
            self._lay_out(self._next if target is not None else None)
        check = self.check if target is None or self.check is None else TargetCheck(self.check, target)
        t_in = time.time()
        self.live = live = LiveScene(self.be, check, self.calib_dir, self.loose or self.trial_loose) if check is not None else None
        try:
            while not self.quit.is_set():
                if self.leaving:
                    self.leaving = False
                    raise Leave
                if self.job is not None and self.job["kind"] != "light":
                    if self.trial is None or self.job["kind"] == "preflight":
                        return self.job
                s = live.now if live is not None else None
                if self.last_preflight is None and s is not None and self.req is None and (s["r"] is not None or time.time() - t_in > 8):
                    self.be.cam_shift_mm = s["mm"]
                    self._preflight(quiet=True)
                why = self._hardware()
                if self._other_light(s):
                    self.job = dict(kind="light")
                if self.job is not None and self.job["kind"] == "light":
                    self._fit_light(s)
                    self.job = None
                r = s["r"] if s is not None else None
                if s is not None:
                    live.loose = self.loose or self.trial_loose
                    why = why or (f"{type(s['error']).__name__}: {s['error']}" if s["error"] is not None else "") or s["msg"] or reason(r)
                    if not why and r is None:
                        why = "measuring"
                    if not why and target is None and home(r).all():
                        why = "every cube is in its bin already, take them out"
                ready, req = not why and (live is None or live.ready(time.time() - 3)), self.req
                if not ready and not why:
                    why = "measuring"
                can_override = target is not None and r is not None and bool(r.get("free")) and not ready
                if self.gw.status["message"] in (TEXT["bus"], TEXT["camera"]) and ready:    # it works again
                    self.push("placing", state="idle", message="", ready=ready)
                if req is None:
                    self.push("placing", ready=ready, hint=why, override=can_override)
                else:
                    left = req["t"] + HANDS_OFF_S - time.time()
                    self.push("countdown", state="starting", ready=ready, hint=why, left=max(0, int(np.ceil(left))))
                    if self.abort:
                        self.req = None
                        self.push("placing", state="estop" if self.abort == "estop" else "stopped", message="Not started")
                    elif left <= 0 and (s is None or s["t"] > req["t"] + HANDS_OFF_S - 0.5 or left < -5):    # measured after the hands left
                        if (ready or (req["override"] and can_override)) and (s is None or s["t"] > req["t"] + HANDS_OFF_S - 0.5):
                            return dict(kind="run", speed=req["speed"], scene=live.take() if live is not None else None, override=req["override"], status=(r or {}).get("status"))
                        self.req = None
                        self.push("placing", state="stopped", message=f"Not started: {why or 'no fresh picture'}", hint=why)
                self.show(s if s is not None else None)
                time.sleep(0.05)
        finally:
            if live is not None:
                live.close(wait=not self.quit.is_set())
            self.live = None
        return None

    def _other_light(self, s) -> bool:
        """The lamp has changed for good (3 s, free runs, nobody has pressed Start): fit the camera to it, at most once a minute."""
        from visor.hw.placing import LIGHT_OK
        v, now = (s or {}).get("light"), time.time()
        if v is None or LIGHT_OK[0] <= v <= LIGHT_OK[1] or self.trial is not None or self.req is not None or self.job is not None:
            self._light_t = None
            return False
        self._light_t = self._light_t or now
        if now - self._light_t < 3.0 or now - self._lit_t < 60.0:
            return False
        self._light_t, self._lit_t = None, now
        return True

    def _fit_light(self, s) -> None:
        from visor.hw.placing import fit_light
        self.push("placing", hint="fitting the camera to the light")
        try:
            self.light = fit_light(self.be.camera, self.check, dict(s["cam"], roi=None))
        except Exception as e:
            self.light = f"did not work: {e}"
        print(f"[station] light: {self.light}")

    # ------------------------------------------------------------------ one run
    def begin(self, speed: str, scfg) -> None:
        """Torque ON (the operator has confirmed in the window), guard and exclusion zone ready."""
        from visor.control.primitives import PARK_Q
        from visor.safety.guard import from_config
        be, sf = self.be, self.be.safety
        _, slow, profile = SPEEDS[speed]
        self.push("running", state="starting", message="")
        self._q0 = be.robot.read_state().q.copy()
        if self.abort:
            raise Abort(self.abort)
        sf.slow = slow
        self._blocked = self._late = 0
        sf.counts.clear()
        sf.connect()
        self.guard = self.gw.guard = from_config(be, self.cfg, self.calib_dir, profile, on_event=lambda e: print(f"[safety] {e}"))
        if be.world is not None:
            be.reset_episode(scfg, PARK_Q)
            self._q0 = PARK_Q.copy()                          # the Mock arm begins there
        elif self.guard.zone is not None:
            self.guard.zone.est.set_camera(be.cam)
        self.guard.new_scene(be.observe_camera()[0], be.joints())
        self.gw.push_status(drive="slow" if slow else "normal", profile=profile, camera_view=camera_view(be))
        if self.feed is not None:
            self.feed.step, self.feed.overlay, self.feed.pictures = -1, {}, True

    def prepare(self, agent) -> None:
        agent.ctrl_steps = 0                                  # a Stop on the way up parks before the episode has set it
        if self.relocate is not None and self.be.world is None:
            self.guard.relocate = lambda: self.relocate(self.be, agent, self.check, self.calib_dir)

    def episode(self, agent, run) -> tuple[dict | None, str]:
        """``run()`` is the agent's episode. Returns (summary or None, "" or why it ended early); the arm is parked and limp."""
        s, why = None, ""
        try:
            s = run()
            self.push("parking", message=f"{s['cubes_correct']}/3 sorted, the arm folds down")
            self._park(agent)
        except Abort as e:
            why = e.why
            if why == "stop" and self.be.safety.state == "ok" and not self.guard.holding:
                self.abort = "" if self.abort == "stop" else self.abort                # the way down can be stopped as well
                sc = agent.sc
                if hasattr(sc, "_q"):                         # the run ended somewhere inside a look or a chunk
                    sc._join()
                    sc.look_done()
                    sc._q.clear()
                    sc._cmd = None
                self.push("parking", message="Stopped, the arm folds down")
                try:
                    self._park(agent)
                except Abort as e2:
                    why = e2.why
        finally:
            self.finish_motion(why)
        return s, "" if s is not None and why == "stop" else why

    def finish_motion(self, why: str = "") -> None:
        state = self.be.safety.state
        time.sleep(0.15)                                      # the last queued step of an early look
        self._limp()
        if state == "estop" or why == "estop":
            self.be.safety.state = "estop"
        if self.guard is not None:
            self.guard.close()
        self.be.guard = self.gw.guard = None                  # a hold that was open at the stop is over
        if self.feed is not None:
            self.feed.pictures = False
        self.req, self.abort = None, ""

    def _park(self, agent) -> None:
        """Up to the park pose, then down along the way the arm came up at the start: torque off must not let it fall."""
        from visor.control.primitives import PARK_Q
        be, exe, q0 = self.be, agent.pc["execute_steps"], self._q0
        look = lambda: (be.observe_camera(), agent._wait_hold())
        for _ in range(8):
            if np.abs(np.asarray(agent.sc.ctrl) - PARK_Q).max() < 0.03:
                break
            agent._exec(agent.builder.home(np.asarray(agent.sc.ctrl).copy())[:exe])
            look()
        agent.sc.joints()                                     # executes what is still queued
        for _ in range(400):
            before = np.asarray(be.ctrl, float).copy()
            if np.abs(q0 - before).max() < 0.02:
                break
            for _ in range(5):
                q = np.asarray(be.ctrl, float)
                d = q0 - q
                be.step(q + d * min(1.0, 0.9 * be.safety.speed_scale * 1.4 * be.dt / max(1e-6, np.abs(d).max())))
            look()
            if np.abs(np.asarray(be.ctrl) - before).max() < 1e-4 and not (self.guard and self.guard.holding):
                break                                         # a joint limit or the camera clearance ends the way down

    def _run(self, speed: str, scene) -> None:
        from visor.hw.placing import with_layout
        from visor.planning.mpc import VisorAgent
        from visor.telemetry.agent_bridge import TelemetryBridge
        from visor.telemetry.bus import Recorder
        be, gw = self.be, self.gw
        tag, seed = "slow" if SPEEDS[speed][1] else "normal", self.seed
        self.seed += 1
        run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{self.source}_{tag}"
        scfg = self._next if be.world is not None else self._scene(seed)
        if scene is not None:
            scfg = with_layout(scfg, scene)
        self._head_start = scene is not None and bool(home(scene).any())
        rec, s, why, t0 = None, None, "", time.time()
        try:
            self.begin(speed, scfg)
            agent = VisorAgent(be, self.cfg, self.wm, mode="full", seed=seed)
            agent.fallback = self.fallback
            self.prepare(agent)
            rec = Recorder(self.bus, run_id, root="logs")
            self.bus.set_header(source=self.source, run_id=run_id, episode_id=0)
            TelemetryBridge(agent, self.bus).attach().marker("episode_start", f"{self.source} {tag} seed {seed}")
            gw.begin(f"{run_id}_0", self.source, seed, "full", "standard")
            t0 = time.time()
            s, why = self.episode(agent, lambda: agent.run_episode(scfg, episode_id=0))
        except Abort as e:                                    # stopped before the episode began
            why = e.why
            self.finish_motion(why)
        except BaseException:
            self.finish_motion()
            raise
        finally:
            if rec is not None:
                rec.close()
        self._finish(run_id, seed, tag, speed, s, why, time.time() - t0)

    def count_slow(self, speed: str, done: dict) -> str | None:
        """Three clean slow runs in a row unlock the faster speeds."""
        if not SPEEDS[speed][1] or self._head_start or self.cfg["camera_mode"] != "overhead_only":
            return None                                       # a cube that was in its bin already proves nothing
        u = self.unlock[1](self.calib_dir, done, {k: int(v) for k, v in self.be.safety.counts.items() if v})
        return f"{u['clean_slow_episodes']}/{self.unlock[2]}"

    def _finish(self, run_id, seed, tag, speed, s, why, wall) -> None:
        done = s or dict(success=False, cubes_correct=0)
        row = dict(episode=0, seed=seed, tag=tag, speed=speed, backend=self.source, success=bool(done["success"]), cubes_correct=int(done["cubes_correct"]),
                   aborted=why, wall_s=round(wall, 1), safety={k: int(v) for k, v in self.be.safety.counts.items() if v},
                   camera_mode=self.cfg["camera_mode"], guard=dict(self.guard.counts) if self.guard else None)
        if s is not None:
            row.update(plan_steps=s["plan_steps"], latency_mean_ms=round(s["latency_mean_ms"], 1), calib=s.get("calib", {}).get("source", "wiggle"),
                       fallback=s["fallback"], twin=s.get("twin"), collision_steps=s.get("collision_steps"), sim_time_s=s["sim_time_s"])
        if u := self.count_slow(speed, done):
            row["unlock"] = u
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / f"{run_id}.json").write_text(json.dumps(dict(run_id=run_id, args=dict(station=True, speed=speed, slow=tag == "slow", backend=self.source, camera_mode=self.cfg["camera_mode"]),
                                                                     episodes=[row]), indent=1, default=str), encoding="utf-8")
        print("[station]", json.dumps(row, default=str))
        self.tally = self._tally()
        if s is not None:
            self.gw.end(s)
            self.push("placing")
        else:
            self.gw._end_recording()
            self.stopped(why)

    def stopped(self, why: str) -> None:
        self.push("placing", state="estop" if why == "estop" else "stopped" if why in ("stop", "load") else "error", message=TEXT.get(why, why))


def home(r: dict) -> np.ndarray:
    """Which cubes lie in their own bin."""
    return np.linalg.norm(r["cube_xy"] - r["bin_xy"], axis=1) < 0.04


def camera_view(be) -> dict:
    """The measured overhead camera, so that the app draws its overlays where the camera really looks."""
    c = be.cam
    return dict({k: float(c[k]) for k in ("fx", "fy", "cx", "cy")}, w=int(c["w"]), h=int(c["h"]), R=np.asarray(c["R"], float).tolist(),
                pos=np.asarray(c["pos"], float).tolist(), dist=np.asarray(c.get("dist", [0.0]), float).tolist())


class WristView:
    """The wrist camera's picture for the window only: in Overhead only mode no model looks at it. If it takes pictures away
    from the overhead camera (USB), or does not open, it stays off."""

    def __init__(self, gw, cam, overhead):
        self.gw, self.cam, self.overhead, self.ok, self.why = gw, cam, overhead, False, "starting"
        self.end = threading.Event()
        self.th = threading.Thread(target=self._loop, name="wrist-view", daemon=True)
        self.th.start()

    def _rate(self, seconds: float = 2.0) -> float:
        n0 = self.overhead.seq
        time.sleep(seconds)
        return (self.overhead.seq - n0) / seconds

    def _loop(self) -> None:
        import cv2
        try:
            before = self._rate()
            self.cam.connect()
            self.cam.read()
            after = self._rate()
            if after < 0.7 * before or after < 10:
                raise RuntimeError(f"it slows the overhead camera down from {before:.0f} to {after:.0f} pictures per second")
            self.ok = True
            while not self.end.wait(0.1):
                f = self.cam.read()
                self.ok = time.time() - f.t < 2.0
                if self.ok:
                    img = f.rgb[..., ::-1]
                    self.gw.show("wrist", cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(), img.shape[1], img.shape[0])
        except Exception as e:
            self.why = str(e)
            print(f"[station] wrist picture off: {e}")
        self.ok = False
        try:
            self.cam.disconnect()
        except Exception:
            pass

    def close(self) -> None:
        self.end.set()
        self.th.join(timeout=3)


class Keys:
    """Space / Esc and C in the terminal act on whatever run is going on (guards come and go with the runs)."""

    def __init__(self, st: Station):
        self.st = st
        self.stop = SimpleNamespace(key=lambda k: st.guard is not None and st.guard.stop.key(k))

    def request_confirm(self) -> bool:
        return self.st.guard is not None and self.st.guard.request_confirm()
