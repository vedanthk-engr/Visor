"""Finale trial runner ("Judge Mode"): runs a trial protocol on sim (accelerated), Mock hardware or the real arm.

One *session* = one protocol on one backend and camera mode, in ``results/v5/trials/<session>/``:

* ``session.json``  the trial list with checked scenes and every unit's state (atomically rewritten);
* ``journal.jsonl`` append-only event log (fsync'd): what happened, when, by whom (operator overrides included);
* ``units/<trial>_<arm>/record.json`` per-unit record, ``video.mp4`` (overhead + wrist [+ screen]), ``final.png``,
  ``logs/`` decision logs (one JSON line per planning decision);
* ``sheets.pdf`` placement sheets; ``scoreboard.json`` live scoreboard.

A unit is one episode: a trial in one arm (``full``; the ablation trials also ``random``: prediction disabled, same
candidate generator and action budget, same scene). Per unit:

1. **freeze guard** verified (models, config, calibration and code unchanged since the freeze) - else the unit refuses;
2. **placement**: the operator places the scene; the on-screen guide must show every object in tolerance (an
   operator override is possible and logged);
3. **zone clear** confirmed (exclusion-zone monitor when the safety guard runs);
4. **autonomous run** - no operator input except stop;
5. **automatic scoring** from the final overhead picture (the robot's own perception, arm at home), then the
   operator confirms or overrides (logged, with reason);
6. record + video written, unit marked ``done``.

Crash safety: the state is written before and after every phase. On resume a unit found ``placing``/``running``/
``scoring`` without a record is **void** (journalled, re-run from placement); a unit with a record is completed, never
re-run. The scoreboard reads only the records of ``done`` units, one per unit: nothing is ever double-counted.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from visor.finale.protocol import Trial, make_trials
from visor.finale.scenegen import TrialScene

RESULTS = Path("results/v5/trials")
PHASES = ("pending", "placing", "running", "scoring", "done")


def _atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_np)
        f.flush()
        os.fsync(f.fileno())
    for k in range(60):                       # Windows refuses while Mission Control is reading the old file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 59:
                raise
            time.sleep(0.05)


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _crash_point(uid: str, phase: str) -> None:
    """Test hook: VISOR_JUDGE_CRASH=<uid>:<phase> kills the process there (power-loss test)."""
    want = os.environ.get("VISOR_JUDGE_CRASH")
    if want and want == f"{uid}:{phase}":
        os._exit(3)


# ---------------------------------------------------------------------- session
class Session:
    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.path = self.dir / "session.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self._lock = threading.Lock()

    # -- creation
    @staticmethod
    def create(folder: Path, protocol: str, base_seed: int, backend: str, camera_mode: str, scenes: list[TrialScene],
               trials: list[Trial], freeze: dict, geometry: dict, counts: dict, note: str = "") -> "Session":
        folder = Path(folder)
        if (folder / "session.json").exists():
            raise FileExistsError(f"{folder} already holds a session: resume it instead")
        folder.mkdir(parents=True, exist_ok=True)
        units = []
        by_id = {s.trial_id: s for s in scenes}
        for t in trials:
            for arm in t.arms:
                units.append(dict(uid=f"{t.trial_id}_{arm}", trial_id=t.trial_id, arm=arm, block=t.block,
                                  condition=t.condition, seed=t.seed, state="pending", attempts=0, record=None))
        data = dict(id=folder.name, protocol=protocol, base_seed=base_seed, backend=backend, camera_mode=camera_mode,
                    counts=counts, created=time.strftime("%Y-%m-%d %H:%M:%S"), freeze=freeze, geometry=geometry, note=note,
                    scenes={k: v.to_dict() for k, v in by_id.items()}, units=units, finished=None)
        _atomic(folder / "session.json", data)
        s = Session(folder)
        s.journal("session_created", protocol=protocol, backend=backend, camera_mode=camera_mode, units=len(units))
        return s

    # -- persistence
    def save(self) -> None:
        with self._lock:
            _atomic(self.path, self.data)

    def journal(self, event: str, **kw) -> None:
        rec = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), ts=round(time.time(), 3), event=event, **kw)
        with open(self.dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_np) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def set_state(self, u: dict, state: str, **kw) -> None:
        u["state"] = state
        u.update(kw)
        self.save()
        self.journal("state", uid=u["uid"], state=state, **kw)

    # -- queries
    def unit(self, uid: str) -> dict:
        return next(u for u in self.data["units"] if u["uid"] == uid)

    def scene(self, trial_id: str) -> TrialScene:
        return TrialScene.from_dict(self.data["scenes"][trial_id])

    def next_unit(self) -> dict | None:
        return next((u for u in self.data["units"] if u["state"] != "done"), None)

    def unit_dir(self, u: dict) -> Path:
        d = self.dir / "units" / u["uid"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def records(self) -> list[dict]:
        out, seen = [], set()
        for u in self.data["units"]:
            if u["state"] == "done" and u.get("record") and u["uid"] not in seen:
                p = self.dir / u["record"]
                if p.exists():
                    out.append(json.loads(p.read_text(encoding="utf-8")))
                    seen.add(u["uid"])
        return out

    # -- crash recovery
    def resume(self) -> list[str]:
        """Repair after a crash: interrupted units are voided (or completed if their record was written)."""
        fixed = []
        for u in self.data["units"]:
            if u["state"] in ("placing", "running", "scoring"):
                rec = self.dir / "units" / u["uid"] / "record.json"
                if rec.exists():
                    u["record"] = str(rec.relative_to(self.dir)).replace("\\", "/")
                    self.set_state(u, "done", resumed="record found: completed")
                    fixed.append(f"{u['uid']}: completed from its record")
                else:
                    void = u.setdefault("void", [])
                    void.append(dict(attempt=u["attempts"], phase=u["state"], at=time.strftime("%H:%M:%S")))
                    self.journal("void", uid=u["uid"], attempt=u["attempts"], phase=u["state"],
                                 reason="interrupted (crash / power loss): not scored, re-run from placement")
                    self.set_state(u, "pending")
                    fixed.append(f"{u['uid']}: attempt {u['attempts']} void (interrupted while {void[-1]['phase']})")
        if fixed:
            self.journal("resumed", fixed=fixed)
        return fixed

    def scoreboard(self) -> dict:
        """Live scoreboard: PS score estimate so far, per condition, ablation pairs (honest "so far" labels)."""
        from visor.finale.simrun import summarize
        rows = self.records()
        units = self.data["units"]
        s = summarize(rows) if rows else dict(blocks={}, per_condition={}, score_estimate={})
        done = {b: sum(1 for u in units if u["block"] == b and u["state"] == "done") for b in {u["block"] for u in units}}
        total = {b: sum(1 for u in units if u["block"] == b) for b in done}
        s["progress"] = dict(done=sum(done.values()), total=len(units), per_block={b: f"{done[b]}/{total[b]}" for b in done})
        s["so_far"] = {"autonomous_sorting": f"from {done.get('standard', 0)}/{total.get('standard', 0)} standard trials",
                       "generalization": f"from {done.get('changed', 0)}/{total.get('changed', 0)} changed-condition trials",
                       "mixed_full_success": f"from {done.get('mixed', 0)}/{total.get('mixed', 0)} mixed trials"}
        s["overrides"] = sum(1 for r in rows if r.get("operator", {}).get("override"))
        s["void_attempts"] = sum(len(u.get("void", [])) for u in units)
        s["session"] = dict(id=self.data["id"], protocol=self.data["protocol"], backend=self.data["backend"],
                            camera_mode=self.data["camera_mode"], freeze=self.data["freeze"].get("name"))
        _atomic(self.dir / "scoreboard.json", s)
        return s


# ---------------------------------------------------------------------- operators
class MockOperator:
    """Stands in for the human in sim / Mock rehearsals. Places the scene with realistic errors (some objects outside
    tolerance), fixes what the guide flags, confirms the score with the true outcome (overrides when the automatic
    score is wrong - which is then visible in the journal)."""
    name = "mock-operator"

    def __init__(self, seed: int = 0, misplace: float = 0.25):
        self.rng = np.random.default_rng(seed)
        self.misplace = misplace

    def place(self, target: dict, rounds: int) -> dict:
        from visor.finale.guide import perturbed
        out = target
        for kind in ("cube", "bin"):
            for i in range(3):
                bad = self.rng.random() < (self.misplace if rounds == 0 else 0.0)
                mm = self.rng.uniform(16, 35) if bad else self.rng.uniform(0, 5)
                deg = self.rng.uniform(-8, 8) if kind == "cube" else 0.0
                out = perturbed(out, self.rng, kind, i, mm, deg)
        return out

    def fix(self, target: dict, placed: dict, status: dict) -> dict:
        import copy
        from visor.finale.guide import perturbed
        out = copy.deepcopy(placed)
        for o in status["objects"]:
            if not o["ok"]:
                key = "cube_xy" if o["kind"] == "cube" else "bin_xy"
                t = perturbed(target, self.rng, o["kind"], o["i"], self.rng.uniform(0, 4), self.rng.uniform(-5, 5))
                out[key][o["i"]] = t[key][o["i"]]
                if o["kind"] == "cube":
                    out["cube_yaw"][o["i"]] = t["cube_yaw"][o["i"]]
        return out

    def zone_clear(self) -> bool:
        return True

    def confirm(self, auto: dict, truth: int | None) -> dict:
        t0 = time.time()
        if truth is None or truth == auto["n_sorted"]:
            return dict(n_sorted=auto["n_sorted"], override=False, by=self.name, reason="", seconds=round(time.time() - t0, 2))
        return dict(n_sorted=int(truth), override=True, by=self.name, seconds=round(time.time() - t0, 2),
                    reason=f"operator counted {truth} sorted, automatic score said {auto['n_sorted']}")


class HumanOperator:
    """The real operator: terminal keys or Mission Control (Judge Mode writes ``answer.json`` in the session folder);
    whichever answers first wins. Every question is also written to ``pending.json`` for the app."""
    name = "operator"

    def __init__(self, session_dir: Path, timeout: float | None = None):
        self.dir = Path(session_dir)
        self.timeout = timeout

    def _ask(self, kind: str, prompt: str, payload: dict, keys: str) -> dict:
        qid = f"{kind}-{time.time():.3f}"
        _atomic(self.dir / "pending.json", dict(id=qid, kind=kind, prompt=prompt, payload=payload, keys=keys))
        ans = self.dir / "answer.json"
        print(f"\n[judge] {prompt}  ({keys})", flush=True)
        t0 = time.time()
        try:
            import msvcrt
        except ImportError:                       # pragma: no cover - not Windows
            msvcrt = None
        buf = ""
        while self.timeout is None or time.time() - t0 < self.timeout:
            if ans.exists():
                try:
                    a = json.loads(ans.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    a = {}
                if a.get("id") == qid:
                    os.remove(ans)
                    a["seconds"] = round(time.time() - t0, 1)
                    a.setdefault("by", "operator (app)")
                    return a
            if msvcrt is not None and msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in "\r\n":
                    a = dict(id=qid, text=buf.strip(), by="operator (terminal)", seconds=round(time.time() - t0, 1))
                    print()
                    return a
                buf += ch
                print(ch, end="", flush=True)
            time.sleep(0.05)
        return dict(id=qid, text="", by="timeout", seconds=round(time.time() - t0, 1))

    def placed_ok(self, status: dict) -> dict:
        lines = [f"  {'OK ' if o['ok'] else '-- '} {o['name']:11s} {o['hint']}" for o in status["objects"]]
        print("\n".join(lines))
        return self._ask("placement", f"placement {status['n_ok']}/{status['n']} in tolerance: Enter = measure again, "
                                      "'go' = start (only when all are OK), 'override <reason>' = start anyway",
                         dict(status=status), "Enter / go / override <reason>")

    def zone_clear(self) -> bool:
        a = self._ask("zone", "Workspace clear of hands and objects? 'clear' to confirm", {}, "clear")
        return a.get("text", "").lower().startswith("clear") or a.get("answer") == "clear"

    def confirm(self, auto: dict, truth: int | None) -> dict:
        a = self._ask("score", f"Automatic score: {auto['n_sorted']}/3 sorted ({auto['detail']}). Enter = confirm, "
                               "or '<n> <reason>' to override", dict(auto=auto), "Enter / <n> <reason>")
        txt = (a.get("text") or "").strip()
        if a.get("n_sorted") is not None:                         # from the app
            n = int(a["n_sorted"])
            return dict(n_sorted=n, override=n != auto["n_sorted"], by=a.get("by"), reason=a.get("reason", ""),
                        seconds=a["seconds"])
        if txt and txt[0].isdigit():
            n = int(txt[0])
            return dict(n_sorted=n, override=n != auto["n_sorted"], by=a["by"], reason=txt[1:].strip(), seconds=a["seconds"])
        return dict(n_sorted=auto["n_sorted"], override=False, by=a["by"], reason="", seconds=a["seconds"])


# ---------------------------------------------------------------------- video
class _H264:
    """MP4 (H.264, yuv420p) through ffmpeg from imageio-ffmpeg - plays in every browser; OpenCV mp4v as a fallback."""

    def __init__(self, path: Path, size: tuple, fps: int):
        import subprocess
        self.cv = None
        try:
            import imageio_ffmpeg
            self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                       "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
                                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                                       "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        except Exception:                          # pragma: no cover - no ffmpeg
            import cv2
            self.p = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, bgr) -> None:
        if self.p is not None:
            self.p.stdin.write(np.ascontiguousarray(bgr).tobytes())
        else:
            self.cv.write(bgr)

    def release(self) -> None:
        if self.p is not None:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        else:
            self.cv.release()


class VideoTap:
    """Records what the cameras deliver during an episode: overhead (+ wrist) side by side, plus an optional screen
    capture of Mission Control (``screen=True``, PIL ImageGrab at ~2 Hz) into ``screen.mp4``."""

    def __init__(self, backend, path: Path, label: str, wrist: bool, screen: bool = False):
        import cv2
        self.cv2, self.be, self.label = cv2, backend, label
        self.path = path
        self.vw = None
        self.n = 0
        self.last_wrist = None
        self.orig_cam = backend.observe_camera
        backend.observe_camera = self._cam
        self.orig_wrist = getattr(backend, "observe_wrist", None) if wrist else None
        if self.orig_wrist is not None:
            backend.observe_wrist = self._wrist
        self.t0 = time.time()
        self.screen = None
        if screen:
            self._stop = threading.Event()
            self.screen = threading.Thread(target=self._screen_loop, daemon=True)
            self.screen.start()

    def _wrist(self, *a, **k):
        f = self.orig_wrist(*a, **k)
        if f is not None and getattr(f, "rgb", None) is not None:
            self.last_wrist = f.rgb
        return f

    def _cam(self, *a, **k):
        out = self.orig_cam(*a, **k)
        try:
            self._frame(out[0])
        except Exception as e:                        # video must never stop a trial
            print(f"[judge] video frame dropped: {e!r}")
        return out

    def _frame(self, rgb) -> None:
        cv2 = self.cv2
        h = 360
        ov = cv2.resize(rgb, (int(rgb.shape[1] * h / rgb.shape[0]), h))
        parts = [ov]
        if self.orig_wrist is not None:
            w = self.last_wrist if self.last_wrist is not None else np.zeros((240, 320, 3), np.uint8)
            parts.append(cv2.resize(w, (int(w.shape[1] * h / w.shape[0]), h)))
        img = np.concatenate(parts, 1)[:, :, ::-1].copy()
        t = float(getattr(self.be, "time", 0.0) or 0.0)
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, f"{self.label}   robot t={t:5.1f} s", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        if self.vw is None:
            self.size = (img.shape[1] // 2 * 2, img.shape[0] // 2 * 2)
            self.vw = _H264(self.path, self.size, 10)
        self.vw.write(cv2.resize(img, self.size))
        self.n += 1

    def _screen_loop(self) -> None:                    # pragma: no cover - needs a desktop
        cv2 = self.cv2
        try:
            from PIL import ImageGrab
        except ImportError:
            return
        vw = None
        while not self._stop.is_set():
            try:
                im = np.asarray(ImageGrab.grab())[:, :, ::-1]
                im = cv2.resize(im, (1280, int(im.shape[0] * 1280 / im.shape[1])) )
                if vw is None:
                    vw = cv2.VideoWriter(str(self.path.with_name("screen.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 2,
                                         (im.shape[1], im.shape[0]))
                vw.write(im)
            except Exception:
                pass
            time.sleep(0.5)
        if vw is not None:
            vw.release()

    def close(self) -> None:
        self.be.observe_camera = self.orig_cam
        if self.orig_wrist is not None:
            self.be.observe_wrist = self.orig_wrist
        if self.screen is not None:
            self._stop.set()
            self.screen.join(timeout=2)
        if self.vw is not None:
            self.vw.release()


# ---------------------------------------------------------------------- runner
class Runner:
    """Executes the units of a :class:`Session` on one backend.

    ``backend``: object with the robot interface (sim Scene, Mock / real HardwareBackend);
    ``models``: dict(cfg, wm, fallback) loaded *from the freeze*; ``freeze_guard``: verified before every unit."""

    def __init__(self, session: Session, backend, models: dict, freeze_guard, operator, guard=None, video: bool = True,
                 screen: bool = False, on_event=None, place_rounds: int = 5, truth=None, live=None):
        self.s, self.be, self.models = session, backend, models
        self.freeze, self.op, self.guard = freeze_guard, operator, guard
        self.video, self.screen = video, screen
        self.on_event = on_event or (lambda e: None)
        self.place_rounds = place_rounds
        self.truth = truth                # callable -> true n_sorted (sim / Mock: the hidden world; real: None)
        self.live = live                  # visor.finale.liveview.LiveView: the running trial in Mission Control
        self.stop_requested = False
        self.current: dict | None = None

    def emit(self, kind: str, **kw) -> None:
        self.on_event(dict(kind=kind, **kw))

    # -- phases
    def _placement(self, u: dict, ts: TrialScene) -> tuple[dict, dict]:
        """Place the scene (operator) until the guide shows every object in tolerance. Returns (placed cfg, log)."""
        from visor.control.primitives import PARK_Q
        from visor.finale import guide
        from visor.sim.randomize import SceneConfig
        target = ts.cfg
        log = dict(rounds=[], override=None)
        sim_twin = getattr(self.be, "world", None) is None and hasattr(self.be, "reset") and not hasattr(self.be, "robot")
        if sim_twin:                                   # simulation: the scene is placed exactly (no operator error)
            log["exact"] = True
            return target, log
        is_mock = getattr(self.be, "world", None) is not None
        auto = hasattr(self.op, "fix")                  # the mock operator places and fixes by itself
        # Mock rig + human operator: nobody can reach into the hidden world, so it is placed exactly; the human still
        # reads the guide and decides
        placed = self.op.place(target, 0) if (is_mock and auto) else target
        for r in range(self.place_rounds if auto else 10 ** 6):
            if is_mock:
                self.be.reset_episode(SceneConfig.from_dict(placed), PARK_Q)
            m = guide.measure(self.be, base=ts.base_after, frames=1)
            st = guide.compare(target, m)
            log["rounds"].append(dict(n_ok=st["n_ok"], bad=[(o["name"], o["err_mm"], o.get("yaw_err_deg")) for o in
                                                            st["objects"] if not o["ok"]]))
            self.emit("placement", uid=u["uid"], status=st)
            try:
                import cv2
                img = guide.overlay(m["rgb"], self.be.camera_params(), target, st, m)
                cv2.imwrite(str(self.s.unit_dir(u) / "guide.png"), img[:, :, ::-1])
            except Exception:
                pass
            if auto:
                if st["placed"]:
                    return placed, log
                placed = self.op.fix(target, placed, st)
                continue
            a = self.op.placed_ok(st)
            txt = (a.get("text") or a.get("answer") or "").strip()
            log["by"] = a.get("by")
            if st["placed"] and txt.lower().startswith("go"):
                return placed, log
            if txt.lower().startswith("override"):
                log["override"] = dict(reason=txt[8:].strip() or "no reason given", by=a.get("by"), status=st)
                self.s.journal("placement_override", uid=u["uid"], **log["override"])
                return placed, log
        raise RuntimeError(f"{u['uid']}: scene not placed in tolerance after {self.place_rounds} rounds")

    def _episode(self, agent, scfg) -> dict:
        return agent.run_episode(scfg, episode_id=0)

    def _auto_score(self, agent) -> dict:
        """Automatic score from the final overhead picture (arm at home) through the robot's own perception."""
        obs = agent.observe(fresh=True)[0]
        mask = np.asarray(obs.sorted_mask, bool)
        vis = np.asarray(obs.cube_visible, bool)
        uncertain = [i for i in range(3) if not vis[i]]
        names = ["red", "green", "blue"]
        detail = ", ".join(f"{names[i]} {('in bin' if vis[i] else 'NOT SEEN CLEARLY, look yourself') if mask[i] else ('not seen' if not vis[i] else 'not in bin')}" for i in range(3))
        return dict(n_sorted=int(mask.sum()), mask=mask.tolist(), visible=vis.tolist(), uncertain=uncertain, detail=detail,
                    source="final overhead picture, robot perception")

    def run_unit(self, u: dict) -> dict:
        from visor.finale.simrun import slim
        from visor.logging.jsonl_logger import JsonlLogger
        from visor.planning.mpc import VisorAgent
        from visor.sim.randomize import SceneConfig
        s = self.s
        ts = s.scene(u["trial_id"])
        d = s.unit_dir(u)
        self.current = u
        # 1. freeze
        fz = self.freeze.verify()
        u["attempts"] += 1
        s.set_state(u, "placing", attempt=u["attempts"])
        _crash_point(u["uid"], "placing")
        self.emit("unit_start", uid=u["uid"], trial=ts.to_dict(), freeze=fz)
        # 2. placement
        placed, plog = self._placement(u, ts)
        # 3. zone clear
        zone = None
        if self.guard is not None and getattr(self.guard, "zone", None) is not None:
            zone = self.guard.status().get("zone")
        if not self.op.zone_clear():
            raise RuntimeError(f"{u['uid']}: operator did not confirm a clear workspace")
        if self.guard is not None:                  # the zone re-learns the empty workspace of THIS scene
            self.guard.new_scene(self.be.observe_camera()[0], self.be.joints())
            zone = self.guard.status().get("zone")
        # 4. autonomous run
        s.set_state(u, "running")
        _crash_point(u["uid"], "running")
        cfg, wm = self.models["cfg"], self.models["wm"] if u["arm"] == "full" else None
        logger = JsonlLogger("logs", root=str(d))
        agent = VisorAgent(self.be, cfg, wm, mode=u["arm"], logger=logger, seed=u["seed"] + 17)
        if self.models.get("fallback") and cfg.get("camera_mode") == "overhead_wrist":
            agent.fallback = self.models["fallback"]
        tap = VideoTap(self.be, d / "video.mp4", f"{s.data['id']}  {u['uid']}  {ts.condition}",
                       wrist=cfg.get("camera_mode") == "overhead_wrist", screen=self.screen) if self.video else None
        counts0 = dict(self.be.safety.counts) if getattr(self.be, "safety", None) is not None else {}
        guard0 = dict(self.guard.counts) if self.guard is not None else {}
        if self.live is not None:
            self.live.begin(agent, u, ts.condition)
        t0, summ = time.time(), None
        try:
            summ = self._episode(agent, SceneConfig.from_dict(placed))
        finally:
            if tap is not None:
                tap.close()
            if self.live is not None:
                self.live.end(summ)
        wall = time.time() - t0
        _crash_point(u["uid"], "after_run")
        # 5. scoring
        s.set_state(u, "scoring")
        auto = self._auto_score(agent)
        try:
            import cv2
            cv2.imwrite(str(d / "final.png"), self.be.observe_camera()[0][:, :, ::-1])
        except Exception:
            pass
        truth = self.truth() if self.truth is not None else None
        op = self.op.confirm(auto, truth)
        if op.get("override"):
            s.journal("score_override", uid=u["uid"], auto=auto["n_sorted"], final=op["n_sorted"], by=op["by"], reason=op["reason"])
        # 6. record
        row = slim(summ)
        for k in ("contact_forces", "contact_link", "contact_load", "decision_ms", "e2e_ms", "pauses", "events"):
            row.pop(k, None)
        lat = np.asarray(summ.get("decision_ms") or [h.get("latency_ms", 0.0) for h in summ.get("history", [])], float)
        safety_counts = {k: int(v) - int(counts0.get(k, 0)) for k, v in (dict(self.be.safety.counts) if
                         getattr(self.be, "safety", None) is not None else {}).items()}
        rec = dict(row, uid=u["uid"], trial_id=u["trial_id"], arm=u["arm"], block=u["block"], condition=u["condition"],
                   seed=u["seed"], attempt=u["attempts"], session=s.data["id"], backend=s.data["backend"],
                   camera_mode=s.data["camera_mode"],
                   success=op["n_sorted"] == 3, cubes_correct=int(op["n_sorted"]),
                   auto=auto, operator=op, truth_n_sorted=truth,
                   placement=plog, zone=zone, freeze=fz, wall_s=round(wall, 1),
                   latency=dict(mean=round(float(lat.mean()), 1) if len(lat) else None,
                                p95=round(float(np.percentile(lat, 95)), 1) if len(lat) else None, n=int(len(lat))),
                   decision_ms=[round(float(x), 1) for x in lat],
                   safety_counts=safety_counts,
                   guard={k: int(v) - int(guard0.get(k, 0)) for k, v in self.guard.counts.items()} if self.guard is not None else None,
                   video="video.mp4" if tap is not None and tap.n else None, frames=tap.n if tap is not None else 0,
                   logs="logs/", scene=ts.cfg, placed=placed, instruction=ts.instruction)
        _atomic(d / "record.json", rec)
        _crash_point(u["uid"], "recorded")
        s.set_state(u, "done", record=str((d / "record.json").relative_to(s.dir)).replace("\\", "/"))
        sb = s.scoreboard()
        self.emit("unit_done", uid=u["uid"], record={k: rec[k] for k in ("success", "cubes_correct", "condition", "arm")},
                  scoreboard=sb)
        self.current = None
        return rec

    def run(self, max_units: int | None = None) -> dict:
        n = 0
        fixed = self.s.resume()
        for f in fixed:
            print(f"[judge] resume: {f}")
        while not self.stop_requested:
            u = self.s.next_unit()
            if u is None:
                self.s.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self.s.save()
                self.s.journal("session_finished")
                break
            if max_units is not None and n >= max_units:
                break
            rec = self.run_unit(u)
            n += 1
            print(f"[judge] {u['uid']:10s} {u['condition']:15s} auto {rec['auto']['n_sorted']}/3 -> final "
                  f"{rec['cubes_correct']}/3{' (override)' if rec['operator'].get('override') else ''}  "
                  f"{rec['sim_time_s']:.1f} s robot, {rec['wall_s']:.1f} s wall, latency {rec['latency']['mean']} ms", flush=True)
        return self.s.scoreboard()


def trials_for(protocol: str, base: int, counts: dict) -> list[Trial]:
    return make_trials(protocol, base, **counts)
