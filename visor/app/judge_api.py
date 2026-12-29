"""Judge Mode endpoints for Mission Control: sessions, live scoreboard, the current unit, the operator's pending
question and its answer (``answer.json``, read by :class:`visor.finale.runner.HumanOperator`)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import HTTPException

from visor.finale.runner import _atomic

TRIALS = Path(__file__).resolve().parents[2] / "results" / "v5" / "trials"


def _read(p: Path, default=None):
    for _ in range(20):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except PermissionError:                  # Windows: the runner is replacing the file at this moment
            time.sleep(0.02)
        except (OSError, json.JSONDecodeError):
            break
    return default


def _folder(sid: str) -> Path:
    p = (TRIALS / sid).resolve()
    if TRIALS.resolve() not in p.parents or not (p / "session.json").exists():
        raise HTTPException(404, f"no session {sid}")
    return p


def mount(app) -> None:
    @app.get("/api/judge/sessions")
    def sessions():
        out = []
        for d in sorted(TRIALS.glob("*/session.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            s = _read(d, {})
            units = s.get("units", [])
            out.append(dict(id=s.get("id", d.parent.name), protocol=s.get("protocol"), backend=s.get("backend"),
                            camera_mode=s.get("camera_mode"), created=s.get("created"), finished=s.get("finished"),
                            done=sum(u["state"] == "done" for u in units), total=len(units),
                            updated=round(d.stat().st_mtime, 1)))
        cur = _read(TRIALS / "current.json", {}) or {}
        return dict(sessions=out, current=Path(cur["session"]).name if cur.get("session") else None)

    @app.get("/api/judge/session/{sid}")
    def session(sid: str, journal: int = 30):
        p = _folder(sid)
        s = _read(p / "session.json", {})
        units = s.get("units", [])
        cur = next((u for u in units if u["state"] in ("placing", "running", "scoring")), None)
        nxt = cur or next((u for u in units if u["state"] != "done"), None)
        scene = s.get("scenes", {}).get(nxt["trial_id"]) if nxt else None
        lines = (p / "journal.jsonl").read_text(encoding="utf-8").splitlines()[-journal:] if (p / "journal.jsonl").exists() else []
        brief = []
        for u in units:
            r = _read(p / u["record"], {}) if u.get("record") else {}
            brief.append(dict(uid=u["uid"], trial_id=u["trial_id"], arm=u["arm"], block=u["block"], condition=u["condition"],
                              seed=u["seed"], state=u["state"], attempts=u["attempts"], void=len(u.get("void", [])),
                              cubes=r.get("cubes_correct"), success=r.get("success"), auto=(r.get("auto") or {}).get("n_sorted"),
                              override=(r.get("operator") or {}).get("override"), time_s=r.get("sim_time_s"),
                              latency=(r.get("latency") or {}).get("mean"), collision=r.get("collision"),
                              holds=r.get("safety_hold")))
        guide = p / "units" / nxt["uid"] / "guide.png" if nxt else None
        return dict(id=s.get("id"), protocol=s.get("protocol"), backend=s.get("backend"), camera_mode=s.get("camera_mode"),
                    created=s.get("created"), finished=s.get("finished"), freeze=s.get("freeze"), counts=s.get("counts"),
                    geometry=(s.get("geometry") or {}).get("source"), units=brief,
                    current=dict(nxt, scene=scene, guide=(f"/results/v5/trials/{sid}/units/{nxt['uid']}/guide.png?t={guide.stat().st_mtime:.0f}"
                                                          if guide is not None and guide.exists() else None)) if nxt else None,
                    pending=_read(p / "pending.json"), scoreboard=_read(p / "scoreboard.json", {}),
                    journal=[json.loads(x) for x in lines if x.strip()],
                    sheets=f"/results/v5/trials/{sid}/sheets.pdf" if (p / "sheets.pdf").exists() else None)

    @app.get("/api/judge/session/{sid}/unit/{uid}")
    def unit(sid: str, uid: str):
        p = _folder(sid) / "units" / uid
        r = _read(p / "record.json")
        if r is None:
            raise HTTPException(404, "no record yet")
        base = f"/results/v5/trials/{sid}/units/{uid}/"
        r["media"] = {k: base + f for k, f in (("video", "video.mp4"), ("final", "final.png"), ("guide", "guide.png"),
                                                ("screen", "screen.mp4")) if (p / f).exists()}
        r.pop("scene", None)
        return r

    @app.post("/api/judge/session/{sid}/answer")
    def answer(sid: str, body: dict):
        p = _folder(sid)
        pend = _read(p / "pending.json")
        if not pend or body.get("id") != pend.get("id"):
            raise HTTPException(409, "that question is no longer pending")
        body = dict(body, by="operator (Mission Control)", at=time.strftime("%H:%M:%S"))
        _atomic(p / "answer.json", body)
        return dict(ok=True)
