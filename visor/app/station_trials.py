"""Scored trials on the robot station (visor/app/station.py): the protocol, the records and the scoreboard are those of
scripts/judge_mode.py; placing, starting, stopping and scoring happen in Mission Control.

    placing    the target outlines lie over the live picture; Start is possible when every object is in place
    running    the arm is powered only between the operator's confirmation and the end of the way down
    scoring    the automatic score, confirmed or corrected (with a reason) in the window

A trial that the operator or the safety layer stops is scored as the cubes lie. A trial that a lost camera, a lost servo
bus or the end of the program interrupts is void and runs again. The real arm uses only frozen models: the freeze is
made when the first session starts and checked before every trial."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from visor.app.station import TEXT, Abort, Leave, Station
from visor.finale.freeze import ROOT, FreezeGuard, FreezeViolation, freeze
from visor.finale.runner import RESULTS, Runner, Session, _atomic, trials_for
from visor.seeds import claim_real_trials

COUNTS = dict(ps_official=("n_standard", "n_changed", "n_ablation"), ps_mixed=("n_mixed", "n_ablation"))
DEFAULT = dict(n_standard=25, n_changed=25, n_ablation=10, n_mixed=25, n_norecal=5)
CHANGED_LOOK = ("lighting", "surface", "combined")


class Void(Exception):
    """This attempt does not count: the same trial runs again."""


class AppOperator:
    """The person at the window. Placement and a clear workspace are part of the start; the score is asked for here."""
    name = "operator (Mission Control)"

    def __init__(self, st: Station, runner: "StationRunner"):
        self.st, self.r = st, runner

    def zone_clear(self) -> bool:
        self.r.power_on()
        return True

    def confirm(self, auto: dict, truth) -> dict:
        st, d, t0 = self.st, self.r.s.dir, time.time()
        qid = f"score-{t0:.3f}"
        _atomic(d / "pending.json", dict(id=qid, kind="score", prompt=f"Automatic score: {auto['n_sorted']}/3", payload=dict(auto=auto), keys=""))
        st.push("scoring", hint="confirm the score")
        try:
            while not st.quit.is_set():
                try:
                    a = json.loads((d / "answer.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    a = {}
                if a.get("id") == qid and a.get("n_sorted") in (0, 1, 2, 3):
                    n = int(a["n_sorted"])
                    if n == auto["n_sorted"] or str(a.get("reason") or "").strip():
                        return dict(n_sorted=n, override=n != auto["n_sorted"], by=a.get("by", self.name), reason=str(a.get("reason") or "").strip(),
                                    seconds=round(time.time() - t0, 1))
                st.show()
                time.sleep(0.1)
            return dict(n_sorted=auto["n_sorted"], override=False, by="nobody: the program was closed, the automatic score stands", reason="",
                        seconds=round(time.time() - t0, 1))
        finally:
            for f in ("pending.json", "answer.json"):
                try:
                    (d / f).unlink(missing_ok=True)
                except OSError:                                    # the window is reading it: an old question is never asked again
                    pass


class StationRunner(Runner):
    def __init__(self, st: Station, speed: str, *a, **kw):
        super().__init__(*a, **kw)
        self.st, self.speed, self.op = st, speed, AppOperator(st, self)

    def show(self, u: dict, note: str = "") -> None:
        done = sum(x["state"] == "done" for x in self.s.data["units"])
        ts = self.s.scene(u["trial_id"])
        self.st.trial = dict(session=self.s.data["id"], uid=u["uid"], trial_id=u["trial_id"], arm=u["arm"], condition=u["condition"], speed=self.speed,
                             instruction=ts.instruction, done=done, total=len(self.s.data["units"]), note=note, objects=[])

    # -- phases of one unit
    def _placement(self, u, ts):
        from visor.sim.randomize import SceneConfig
        st = self.st
        self.guard = None
        self.show(u, getattr(self, "note", ""))
        st.trial_loose = u["condition"] in CHANGED_LOOK
        self.placed = target = ts.cfg
        st._next = SceneConfig.from_dict(target)
        while True:
            job = st._place(target)
            if job is None:
                raise Leave
            if job["kind"] != "preflight":
                break
            st._preflight()
            st.job = None
        log = dict(rounds=[], override=None, by="operator (Mission Control)", exact=st.be.world is not None)
        status, r = job.get("status"), job["scene"]
        if status is not None:
            log["rounds"].append(dict(n_ok=status["n_ok"], bad=[(o["name"], o["err_mm"], o.get("yaw_err_deg")) for o in status["objects"] if not o["ok"]]))
        if job["override"]:
            log["override"] = dict(reason=job["override"], by=log["by"], status=status)
            self.s.journal("placement_override", uid=u["uid"], **log["override"])
        if (jpg := st.gw.frames.get("overhead")) is not None:
            import cv2
            cv2.imwrite(str(self.s.unit_dir(u) / "guide.png"), cv2.imdecode(np.frombuffer(jpg, np.uint8), 1))
        if r is not None:                                          # where the objects really lie
            target = dict(target, cube_xy=r["cube_xy"].round(4).tolist(), cube_yaw=r["cube_yaw"].round(3).tolist(), bin_xy=r["bin_xy"].round(4).tolist())
        return target, log

    def power_on(self) -> None:
        self.st.begin(self.speed, self.st._next)
        self.guard = self.st.guard

    def _episode(self, agent, scfg) -> dict:
        st, got, self.score = self.st, {}, None
        t0 = time.time()
        st.prepare(agent)

        def run():
            got.update(agent.run_episode(scfg, episode_id=0))
            self.score = Runner._auto_score(self, agent)           # the arm is folded away: nothing hides a cube
            return got
        s, why = st.episode(agent, run)
        if why in ("bus", "camera"):
            raise Void(TEXT[why])
        if st.quit.is_set() and not got:
            raise Void("the program was closed during the run")
        if not got:                                                # stopped by hand or by the safety layer: counts as it stands
            c = st.be.safety.counts
            got = dict(success=False, cubes_correct=0, sim_time_s=round(time.time() - t0 if st.be.world is None else float(st.be.time), 1), retries=0,
                       plan_steps=int(getattr(agent, "n_obs", 0)), mode=agent.mode, condition=scfg.condition, seed=scfg.seed, collisions=0, surprises=0,
                       estops=int(c.get("estop", 0)) if why != "estop" else 0, events=list(getattr(agent, "events", [])), history=[], fallback=agent.fallback_info,
                       operator_estops=int(why in ("stop", "estop")), hard_stops=int(why in ("hard_stop", "load")), stopped=why)
        self.why = why
        return got

    def _auto_score(self, agent) -> dict:
        if self.why:                                               # after the live view has closed the run
            self.st.stopped(self.why)
        self.st.push("scoring", hint="measuring the result")
        if self.score is not None:
            return self.score
        from visor.finale import guide
        try:                                                       # stopped: count what the overhead camera sees
            m = guide.measure(self.st.be, frames=1)
            d = np.linalg.norm(np.asarray(m["cube_xy"], float) - np.asarray(m["bin_xy"], float), axis=1)
        except Exception as e:
            print(f"[trials] automatic score failed: {e!r}")
            d = np.full(3, np.nan)
        mask, seen = np.nan_to_num(d, nan=9.0) < 0.04, np.isfinite(d)
        words = [f"{n} {'in bin' if a else 'not in bin' if b else 'not seen'}" for n, a, b in zip(("red", "green", "blue"), mask, seen)]
        return dict(n_sorted=int(mask.sum()), mask=mask.tolist(), visible=seen.tolist(), uncertain=np.flatnonzero(~seen).tolist(), detail=", ".join(words),
                    source="overhead picture after the stop")

    # -- session
    def run(self, max_units=None) -> dict:
        s, st, self.note = self.s, self.st, ""
        for f in s.resume():
            print(f"[trials] resume: {f}")
        while not st.quit.is_set():
            u = s.next_unit()
            if u is None:
                s.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                s.save()
                s.journal("session_finished")
                break
            try:
                rec = self.run_unit(u)
                self.note = ""
                st._head_start = bool(rec["placement"].get("override"))
                if u["arm"] == "full" and (k := st.count_slow(self.speed, dict(success=rec["success"], cubes_correct=rec["cubes_correct"]))):
                    print(f"[trials] clean slow runs: {k}")
                print(f"[trials] {u['uid']} {u['condition']} auto {rec['auto']['n_sorted']}/3, final {rec['cubes_correct']}/3")
            except Leave:
                u["attempts"] -= 1                                 # nothing was attempted
                s.set_state(u, "pending", left=time.strftime("%H:%M:%S"))
                break
            except FreezeViolation:
                raise
            except Exception as e:
                st.finish_motion()
                why = TEXT.get(str(e), str(e)) if isinstance(e, (Void, Abort)) else f"{type(e).__name__}: {e}"
                if not isinstance(e, (Void, Abort)):
                    import traceback
                    traceback.print_exc()
                u.setdefault("void", []).append(dict(attempt=u["attempts"], phase=u["state"], at=time.strftime("%H:%M:%S"), reason=why[:200]))
                s.journal("void", uid=u["uid"], attempt=u["attempts"], phase=u["state"], reason=why[:300])
                s.set_state(u, "pending")
                self.note = f"The last attempt does not count: {why}"[:200]
                st.gw._end_recording()
                st.push("placing", state="error", message=self.note)
                st.quit.wait(0.5)
            finally:
                st.trial_loose = False
        return s.scoreboard()


def _freeze(st: Station, folder: Path, again: bool) -> FreezeGuard:
    """The frozen models, config and calibration this session runs on."""
    if st.source == "mock":
        from judge_mode import rehearsal_freeze
        g = rehearsal_freeze(folder, st.config, st.calib_dir, _modes(st))
        if g.problems():
            raise RuntimeError("The program has changed since this rehearsal began. Begin a new one.")
        return g
    g = FreezeGuard(ROOT)
    if g.frozen and (bad := g.problems()):
        if not again:
            raise RuntimeError(f"The freeze {g.record['name']} does not match any more ({bad[0]}). Tick 'Freeze again' to start with what is here now.")
        g.release("replaced from Mission Control: " + bad[0])
        g = FreezeGuard(ROOT)
    if not g.frozen:
        from visor.modes import find_pack
        packs = {m: find_pack(dict(st.cfg, camera_mode=m), m).root for m in _modes(st)}
        freeze(f"real_station_{time.strftime('%Y%m%d_%H%M%S')}", packs, ROOT / st.config, st.calib_dir, note="made by Mission Control at the start of a trial session")
        g = FreezeGuard(ROOT)
    if st.cfg["camera_mode"] not in g.record["modes"]:
        raise RuntimeError(f"The freeze {g.record['name']} has no {st.cfg['camera_mode']} models.")
    g.verify()
    return g


def _modes(st: Station) -> list[str]:
    m = st.cfg["camera_mode"]
    return [m] + ["overhead_only"] * (m == "overhead_wrist")


def new_session(st: Station, job: dict, folder: Path, fz: dict) -> Session:
    from visor.finale.scenegen import Geometry, generate_all
    from visor.seeds import guard_validation, in_checked_out
    protocol = job.get("protocol", "ps_official")
    if protocol not in COUNTS:
        raise ValueError("Choose the official or the mixed protocol.")
    counts = dict(DEFAULT)
    for k in COUNTS[protocol]:
        counts[k] = max(0, min(DEFAULT[k], int(job.get(k, DEFAULT[k]))))
    base = claim_real_trials("Mission Control", ROOT / RESULTS) if st.source == "real" else 1300000
    trials = trials_for(protocol, base, counts)
    # the base is clamped and was measured by touch: scenes that move it are left out, and the session says so
    moved = [t.trial_id for t in trials if t.condition in ("base_relocation", "combined")]
    trials = [t for t in trials if t.trial_id not in moved]
    if not trials:
        raise ValueError("No trials: choose at least one.")
    seeds = [t.seed for t in trials]
    in_checked_out(seeds, "real_trials") if st.source == "real" else guard_validation(seeds)
    geom = Geometry.from_calib(st.calib_dir)
    scenes = generate_all(trials, geom, camera_down=st.down)
    note = f"fixed base: {len(moved)} scenes that move the base are left out ({', '.join(moved)})" if moved else ""
    s = Session.create(folder, protocol, base, st.source, st.cfg["camera_mode"], scenes, trials, fz, geom.to_dict(), counts, note)
    if job.get("sheets"):
        from visor.finale.sheets import write_sheets
        write_sheets(scenes, folder / "sheets.pdf", session=s.data["id"], paper="A3")
    return s


def run_session(st: Station, job: dict) -> None:
    """One trial session, new or resumed, until it is finished or the operator leaves it."""
    from judge_mode import load_models
    from visor.finale.liveview import LiveView
    st.push("checking", hint="preparing the trials: scenes, freeze, models", message="")
    root, speed, mode = ROOT / RESULTS, job.get("speed", "slow"), st.cfg["camera_mode"]
    if job.get("resume"):
        folder = root / Path(str(job["resume"])).name
        s = Session(folder)
        if s.data["backend"] != st.source or s.data["camera_mode"] != mode:
            raise RuntimeError(f"That session belongs to {s.data['backend']}, {s.data['camera_mode']}.")
        if s.data["finished"]:
            raise RuntimeError("That session is complete.")
        g = _freeze(st, folder, bool(job.get("refreeze")))
        fz = g.verify()
        if fz["name"] != s.data["freeze"].get("name"):
            s.journal("freeze_changed", old=s.data["freeze"].get("name"), new=fz)
        s.journal("resume", speed=speed)
    else:
        folder = root / (time.strftime("%Y%m%d_%H%M%S") + f"_{st.source}_{mode}_{job.get('protocol', 'ps_official')}")
        folder.mkdir(parents=True)
        g = _freeze(st, folder, bool(job.get("refreeze")))
        s = new_session(st, job, folder, g.verify())
        s.journal("started", speed=speed)
    fz = g.verify()
    models = load_models(g, mode)
    (root / "current.json").write_text(json.dumps(dict(session=str(s.dir))), encoding="utf-8")
    st.gw.push_status(trial_session=s.data["id"], freeze=dict(name=fz["name"], code_hash=fz["code_hash"], wm=fz["wm"]))
    truth = (lambda: int(st.be.gt_sorted().sum())) if st.be.world is not None else None
    r = StationRunner(st, speed, s, st.be, models, g, None, truth=truth, live=LiveView(st.gw, st.bus, st.source, s.data["id"]))
    try:
        sb = r.run()
        p = sb["progress"]
        print(f"[trials] {p['done']}/{p['total']} units done, {s.dir}")
        st.gw.push_status(state="idle", message=f"Trials: {p['done']} of {p['total']} done" + (", session complete" if s.data["finished"] else ", session paused"))
    finally:
        st.trial, st.trial_loose, st.leaving = None, False, False
        st.gw.push_status(trial_session=None, trial=None)
