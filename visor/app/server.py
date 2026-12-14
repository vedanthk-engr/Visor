"""VISOR Mission Control server: FastAPI + WebSocket.

  GET  /                       built frontend (visor/app/frontend/dist)
  GET  /robot/...              SO-101 URDF + meshes for the 3-D twin
  WS   /ws                     live telemetry (JSON) out; control commands in
  GET  /api/status             session status
  POST /api/control            {cmd: start|pause|resume|step|stop|estop, ...}
  GET  /api/runs               recorded runs (logs/*/telemetry.jsonl)
  GET  /api/replay/{run}       all messages of a run (frames as URLs) for client-side scrubbing
  GET  /api/frame/{run}/{f}    one recorded JPEG frame
  GET  /api/results            v1 / v2 result tables for the results browser
  POST /api/calibrate/{name}   run a calibration sub-command on the Mock rig
  GET  /api/label/frames, POST /api/label   labelling panel (real frames -> data/real_labels)
"""
from __future__ import annotations

import asyncio
import csv
import json
import queue
from pathlib import Path

import msgspec
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from visor.paths import load_config, paths
from visor.telemetry import schema as S
from visor.telemetry.bus import Bus

ROOT = Path(__file__).resolve().parents[2]
DIST = Path(__file__).resolve().parent / "frontend" / "dist"
_enc = msgspec.json.Encoder()


def pick_checkpoint(cfg) -> str | None:
    P = paths(cfg)
    for p in (P["frozen"] / "visor_wm.pt", P["checkpoints"] / "default.pt"):
        if (ROOT / p).exists():
            return str(ROOT / p)
    return None


def create_app(cfg_path: str = "config.yaml", bus: Bus | None = None) -> FastAPI:
    from visor.app.session import Session

    cfg = load_config(ROOT / cfg_path)
    bus = bus or Bus()
    session = Session(bus, cfg, pick_checkpoint(cfg), ROOT)
    app = FastAPI(title="VISOR Mission Control")
    app.state.bus, app.state.session, app.state.cfg = bus, session, cfg

    # ------------------------------------------------------------------ static
    app.mount("/robot", StaticFiles(directory=str(ROOT / "assets" / "so101")), name="robot")
    if (DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")

    @app.get("/")
    def index():
        f = DIST / "index.html"
        if f.exists():
            return FileResponse(f)
        return HTMLResponse("<h2>VISOR Mission Control</h2><p>frontend not built: cd visor/app/frontend && npm run build</p>")

    # ------------------------------------------------------------------ control
    @app.get("/api/status")
    def status():
        s = dict(session.status)
        s["checkpoint"] = Path(session.wm_path).name if session.wm_path else None
        s["running"] = session.running()
        s["speed"] = session.speed
        return s

    @app.post("/api/control")
    async def control(body: dict):
        return JSONResponse(handle_command(session, body))

    # ------------------------------------------------------------------ runs / replay
    @app.get("/api/runs")
    def runs():
        out = []
        for f in sorted((ROOT / "logs").glob("*/telemetry.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            out.append(dict(run=f.parent.name, bytes=f.stat().st_size, mtime=f.stat().st_mtime))
        return out[:200]

    @app.get("/api/replay/{run}")
    def replay(run: str):
        f = ROOT / "logs" / run / "telemetry.jsonl"
        if not f.exists():
            return JSONResponse({"error": "no such run"}, status_code=404)
        lines = [ln for ln in f.read_bytes().splitlines() if ln.strip()]
        return Response(b"[" + b",".join(lines) + b"]", media_type="application/json")

    @app.get("/api/frame/{run}/frames/{name}")
    def frame(run: str, name: str):
        return FileResponse(ROOT / "logs" / run / "frames" / name, media_type="image/jpeg")

    # ------------------------------------------------------------------ results
    @app.get("/api/results")
    def results():
        out = {}
        for ver in ("v1", "v2"):
            d = ROOT / "results" / ver
            if not d.exists():
                continue
            r = {}
            for name in ("summary.json", "world_model_eval.json", "freeze.json", "surprise_threshold.json",
                         "prediction_evidence.json", "conformal.json", "sysid.json", "perception_eval.json",
                         "reach_sweep.json"):
                p = d / name
                if p.exists():
                    try:
                        r[name[:-5]] = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            for name in ("eval_trials.csv", "ablation.csv", "disturbance.csv", "disturbance_val.csv", "upgrades.csv"):
                p = d / name
                if p.exists():
                    r[name[:-4]] = list(csv.DictReader(open(p, encoding="utf-8")))
            r["plots"] = [f"/results/{ver}/plots/{p.name}" for p in sorted((d / "plots").glob("*.png"))] \
                if (d / "plots").exists() else []
            out[ver] = r
        rounds = ROOT / "results" / "rounds" / "rounds.json"
        if rounds.exists():
            out["rounds"] = json.loads(rounds.read_text(encoding="utf-8"))
        return out

    app.mount("/results", StaticFiles(directory=str(ROOT / "results")), name="results")

    # ------------------------------------------------------------------ calibration / labelling
    @app.post("/api/calibrate/{name}")
    def calibrate(name: str):
        from visor.hw.calibrate import run_mock_calibration
        try:
            res = run_mock_calibration(name)
        except Exception as e:  # report, never crash the app
            res = dict(name=name, ok=False, residuals={}, values={}, error=repr(e))
        bus.publish(S.CalibrationResult(name=name, ok=bool(res.get("ok")), residuals=res.get("residuals", {}),
                                        values=res.get("values", {}), source="mock"))
        return res

    @app.post("/api/calibration_result")
    def calibration_result(body: dict):
        """Results pushed by scripts/hw_calibrate.py (real or Mock) -> telemetry -> calibration panel."""
        bus.publish(S.CalibrationResult(name=str(body.get("name", "")), ok=bool(body.get("ok")),
                                        residuals={k: v for k, v in (body.get("residuals") or {}).items()},
                                        values={k: v for k, v in (body.get("values") or {}).items()},
                                        source=str(body.get("source", "real"))))
        return {"ok": True}

    @app.get("/api/label/frames")
    def label_frames():
        d = ROOT / "data" / "real_frames"
        return sorted(p.name for p in d.glob("*.jpg")) if d.exists() else []

    @app.get("/api/label/frame/{name}")
    def label_frame(name: str):
        return FileResponse(ROOT / "data" / "real_frames" / name, media_type="image/jpeg")

    @app.post("/api/label")
    def label(body: dict):
        d = ROOT / "data" / "real_labels"
        d.mkdir(parents=True, exist_ok=True)
        (d / (Path(body["frame"]).stem + ".json")).write_text(json.dumps(body, indent=1), encoding="utf-8")
        return {"ok": True, "n": len(list(d.glob("*.json")))}

    # ------------------------------------------------------------------ websocket
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q = bus.queue(maxsize=600)
        with bus._lock:
            put_fn = next(f for f in reversed(bus._subs) if getattr(f, "q", None) is q)
        await sock.send_text(json.dumps({"type": "hello", "status": status()}))

        async def sender():
            loop = asyncio.get_running_loop()
            while True:
                batch = await loop.run_in_executor(None, _drain, q)
                for m in batch:
                    await sock.send_text(_enc.encode(m).decode())

        async def receiver():
            while True:
                msg = await sock.receive_text()
                try:
                    body = json.loads(msg)
                except Exception:
                    continue
                res = handle_command(session, body)
                await sock.send_text(json.dumps({"type": "ack", "cmd": body.get("cmd"), "result": res,
                                                 "status": status()}))

        async def ticker():
            while True:
                await asyncio.sleep(0.5)
                await sock.send_text(json.dumps({"type": "status", "status": status()}))

        tasks = [asyncio.create_task(t()) for t in (sender, receiver, ticker)]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            bus.unsubscribe(put_fn)

    return app


def _drain(q: "queue.Queue", timeout: float = 0.1, max_n: int = 200) -> list:
    out = []
    try:
        out.append(q.get(timeout=timeout))
        while len(out) < max_n:
            out.append(q.get_nowait())
    except queue.Empty:
        pass
    return out


def handle_command(session, body: dict) -> dict:
    cmd = body.get("cmd")
    if cmd == "start":
        return session.start(source=body.get("source", "sim"), condition=body.get("condition", "combined"),
                             seed=body.get("seed"), mode=body.get("mode", "full"), speed=body.get("speed", 1.0),
                             replay_run=body.get("run"), gaps_level=body.get("gaps_level", 1.0))
    if cmd == "pause":
        session.pause()
    elif cmd == "resume":
        session.resume()
    elif cmd == "step":
        session.single_step()
    elif cmd == "stop":
        session.stop()
    elif cmd == "estop":
        session.estop(body.get("source", "app"))
    elif cmd == "speed":
        session.speed = float(body.get("value", 1.0))
    elif cmd == "approve":
        return dict(ok=False, error="approve (shadow -> real) is handled by scripts/run_real.py, which owns the arm")
    else:
        return dict(ok=False, error=f"unknown command {cmd!r}")
    return dict(ok=True)
