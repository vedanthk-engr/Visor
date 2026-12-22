"""VISOR Mission Control gateway (process D): FastAPI, two binary WebSockets, REST for recorded and computed results.

  WS   /ws                     msgpack: state 60 Hz, decisions, perception, events, status; JSON commands in
  WS   /ws/frames              msgpack: newest JPEG per camera (30 fps)
  GET  /mjpeg/{camera}         multipart fallback for the cameras
  POST /api/control            the same commands over HTTP
  GET  /api/{status,runs,results,model,perf,hardware,doc/...}
  GET  /api/runs/{run}/stream  a recorded run (length-prefixed wire messages)
  POST /api/calibrate/{name}   calibration on the Mock rig; /api/label* labelling of real frames
"""
from __future__ import annotations

import asyncio
import csv
import json
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from visor.paths import load_config, paths
from visor.runtime import wire
from visor.telemetry import schema as S

ROOT = Path(__file__).resolve().parents[2]
DIST = Path(__file__).resolve().parent / "frontend" / "dist"


def pick_checkpoint(cfg) -> str | None:
    if cfg.get("camera_mode"):                        # v4: one verified model set per camera mode
        from visor.modes import find_pack
        try:
            return find_pack(cfg).wm
        except Exception as e:
            print(f"[app] no models for {cfg['camera_mode']}: {e}")
            return None
    P = paths(cfg)
    for p in (P["frozen"] / "visor_wm.pt", P["checkpoints"] / "default.pt"):
        if (ROOT / p).exists():
            return str(ROOT / p)
    return None


def _safe(base: Path, *parts: str) -> Path | None:
    """Existing path below ``base`` or None (no traversal)."""
    p = base.joinpath(*parts).resolve()
    return p if p.is_relative_to(base.resolve()) and p.exists() else None


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect_results() -> dict:
    """Every result table of v1 to v4, straight from disk (nothing in the UI is typed in by hand)."""
    out: dict = {}
    for ver in ("v1", "v2", "v3", "v4"):
        d = ROOT / "results" / ver
        if not d.exists():
            continue
        r: dict = {p.stem: read_json(p) for p in sorted(d.glob("*.json"))
                   if p.stat().st_size < 60_000}              # per-decision dumps (MBs) stay on disk
        r.update({p.stem: read_csv(p) for p in sorted(d.glob("*.csv"))})
        r["plots"] = [f"/results/{ver}/plots/{p.name}" for p in sorted((d / "plots").glob("*.png"))]
        out[ver] = r
    out["rounds"] = [dict(name=d.name, summary=read_json(d / "summary.json"),
                          failures=(d / "failures.md").read_text(encoding="utf-8") if (d / "failures.md").exists() else "")
                     for d in sorted((ROOT / "results" / "v3" / "rounds").glob("round_*"))]
    out["validation"] = read_csv(ROOT / "results" / "v3" / "val" / "log.csv")
    out["validation_v4"] = read_csv(ROOT / "results" / "v4" / "val" / "log.csv")
    return out


def create_app(cfg_path: str = "config.yaml", runtime: bool = True, gateway=None, camera_mode: str | None = None) -> FastAPI:
    """``gateway``: an :class:`visor.app.external.ExternalGateway` when another program owns the run (real arm)."""
    from visor.app.gateway import Client, Gateway
    cfg = load_config(ROOT / cfg_path)
    if camera_mode:
        cfg["camera_mode"] = camera_mode
    gw = gateway or Gateway(cfg, pick_checkpoint(cfg), ROOT)

    @asynccontextmanager
    async def life(app):
        if runtime:
            gw.start(asyncio.get_running_loop())
        yield
        if runtime:
            await run_in_threadpool(gw.close)

    app = FastAPI(title="VISOR Mission Control", lifespan=life)
    app.state.gw, app.state.cfg = gw, cfg
    if (DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")
    (ROOT / "outputs").mkdir(exist_ok=True)
    app.mount("/results", StaticFiles(directory=str(ROOT / "results")), name="results")
    app.mount("/outputs", StaticFiles(directory=str(ROOT / "outputs")), name="outputs")

    from visor.app.judge_api import mount as mount_judge
    mount_judge(app)                       # v5 Judge Mode: sessions, scoreboard, operator questions

    # ------------------------------------------------------------------ live
    @app.get("/api/status")
    def status():
        return dict(gw.status, perf=gw.perf, running=gw.status["state"] in ("running", "paused", "starting"),
                    checkpoint=Path(gw.wm_path).name if gw.wm_path else None)

    @app.post("/api/control")
    async def control(body: dict):
        return JSONResponse(gw.command(body))

    async def serve(sock: WebSocket, client: Client, group: set, on_cmd=None):
        async def sender():
            while True:
                for b in await client.pop():
                    await sock.send_bytes(b)

        async def receiver():
            while True:
                m = await sock.receive()
                if m["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if on_cmd is not None and m.get("text"):
                    try:
                        on_cmd(json.loads(m["text"]))
                    except (ValueError, KeyError, TypeError):
                        continue
        group.add(client)
        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            group.discard(client)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        c = Client()
        for b in gw.hello():
            c.offer(None, b)

        def on_cmd(body):
            if body.get("cmd") == "ping":             # clock offset and round-trip measurement
                c.offer(None, wire.enc.encode(dict(type="pong", id=body.get("id"), wall=time.time())))
                return
            res = gw.command(body)
            c.offer(None, wire.enc.encode(dict(type="ack", id=body.get("id"), cmd=body.get("cmd"), result=res)))
        await serve(sock, c, gw.clients, on_cmd)

    @app.websocket("/ws/frames")
    async def ws_frames(sock: WebSocket):
        await sock.accept()
        await serve(sock, Client(), gw.fclients)

    @app.get("/mjpeg/{camera}")
    async def mjpeg(camera: str):
        async def gen():
            last = None
            while True:
                j = gw.frames.get(camera)
                if j is not None and j is not last:
                    last = j
                    yield b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n"
                await asyncio.sleep(0.03)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")

    # ------------------------------------------------------------------ recorded runs
    @app.get("/api/runs")
    def runs():
        out = []
        live = gw.rec.dir.name if gw.rec is not None else None
        for f in sorted((ROOT / "logs").glob("*/stream.bin"), key=lambda p: p.stat().st_mtime, reverse=True)[:200]:
            try:
                with open(f, "rb") as h:
                    n = struct.unpack("<I", h.read(4))[0]
                    m = wire.dec.decode(h.read(n))
            except Exception:
                continue
            out.append(dict(run=f.parent.name, bytes=f.stat().st_size, mtime=f.stat().st_mtime, live=f.parent.name == live,
                            **{k: m.get(k) for k in ("source", "condition", "seed", "mode", "disturb", "checkpoint", "camera_mode", "pack")}))
        return out

    @app.get("/api/runs/{run}/stream")
    def stream(run: str):
        f = _safe(ROOT / "logs", run, "stream.bin")
        return FileResponse(f, media_type="application/octet-stream") if f else JSONResponse({"error": "no such run"}, 404)

    # ------------------------------------------------------------------ computed results
    @app.get("/api/results")
    def results():
        return collect_results()

    def held_out(cid: str):
        """Test-episode errors of the loaded world model (files are matched by the checkpoint's hash)."""
        for p in (ROOT / "results" / "v4" / "wm_eval").glob("*.json"):
            r = read_json(p) or {}
            if r.get("checkpoint_id") == cid:
                return r.get("test")
        r = read_json(ROOT / "results" / "v3" / "world_model_eval.json") or {}
        return r if r.get("checkpoint_id", cid) == cid else None

    @app.get("/api/model")
    def model():
        from visor.models.ensemble import WorldModelEnsemble
        if not gw.wm_path:
            return JSONResponse({"error": "no checkpoint"}, 404)
        e = WorldModelEnsemble.load(gw.wm_path)
        info = e.info or {}
        return dict(kind=e.kind, params=e.n_params, members=len(e.members), checkpoint=Path(gw.wm_path).name,
                    checkpoint_id=e.checkpoint_id, config=e.mcfg, train_seconds=info.get("train_seconds"),
                    n_train=info.get("n_train"), upgrades=cfg.get("upgrades", {}), planner=cfg["planner"],
                    eval=held_out(e.checkpoint_id), conformal=read_json(Path(gw.wm_path).with_name("conformal.json")),
                    calibration=((read_json(Path(gw.wm_path).with_name("events.json")) or {}).get("report") or {}).get("collision"))

    @app.get("/api/perf")
    def perf():
        d = ROOT / "results" / "v4" / "perf"
        d = d if d.exists() else ROOT / "results" / "v3" / "perf"
        return {str(p.relative_to(d)).replace("\\", "/"): read_json(p) for p in sorted(d.rglob("*.json"))
                if "speedscope" not in p.name}

    @app.get("/api/about")
    def about():
        import importlib.metadata as im
        import os
        import platform

        from visor.modes import git_commit

        def ver(p):
            try:
                return im.version(p)
            except im.PackageNotFoundError:
                return None
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()]
        except Exception:
            ports = []
        return dict(version="VISOR v4", commit=git_commit()[:10], python=platform.python_version(), mujoco=ver("mujoco"), torch=ver("torch"),
                    onnxruntime=ver("onnxruntime"), cpus=os.cpu_count(), serial_ports=ports)

    @app.get("/api/hardware")
    def hardware():
        from dataclasses import asdict

        import yaml

        from visor.hw.joint_map import JointMap
        from visor.hw.safety_real import SafetyConfig
        calib = {}
        for p in sorted((ROOT / "calib").rglob("*")):
            if p.suffix in (".json", ".yaml") and p.stat().st_size < 200_000:
                try:
                    calib[str(p.relative_to(ROOT / "calib")).replace("\\", "/")] = dict(
                        mtime=p.stat().st_mtime, data=yaml.safe_load(p.read_text(encoding="utf-8")))
                except Exception:
                    continue
        sc = {k: v for k, v in asdict(SafetyConfig()).items() if k != "limits_rad"}
        todo = ROOT / "HARDWARE_TODO.md"
        return dict(hw=cfg.get("hw", {}), calib=calib, safety=sc, control=cfg["control"],
                    limits=JointMap.load().limits_rad.tolist(),
                    todo=todo.read_text(encoding="utf-8") if todo.exists() else "")

    @app.get("/api/doc/{name}")
    def doc(name: str):
        allowed = {"report": "outputs/report_v4.html" if (ROOT / "outputs/report_v4.html").exists() else "outputs/report_v3.html", "pitch": "PITCH_NOTES.md", "readme": "README.md",
                   "decisions": "DECISIONS.md", "architecture": "docs/ARCHITECTURE_V4.md"}
        p = ROOT / allowed.get(name, "-")
        return FileResponse(p) if p.is_file() else JSONResponse({"error": "not available yet"}, 404)

    # ------------------------------------------------------------------ calibration / labelling
    @app.post("/api/calibrate/{name}")
    def calibrate(name: str):
        from visor.hw.calibrate import run_mock_calibration
        try:
            res = run_mock_calibration(name)
        except Exception as e:  # report, never crash the app
            res = dict(name=name, ok=False, residuals={}, values={}, error=repr(e))
        res = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        gw.publish(S.CalibrationResult(name=name, ok=bool(res.get("ok")), residuals=res.get("residuals", {}),
                                       values=res.get("values", {}), source="mock"))
        return res

    @app.get("/api/wizard")
    def wizard_steps():
        from visor.hw.wizard import STEPS
        return dict(steps=STEPS)

    @app.post("/api/wizard/{step}")
    def wizard_step(step: str):
        """One bring-up wizard step on the Mock rig (the real rig: the step's command, typed confirmation)."""
        from visor.hw.wizard import run_mock
        try:
            res = run_mock(step, cfg.get("camera_mode", "overhead_wrist"))
        except Exception as e:  # report, never crash the app
            res = dict(name=step, ok=False, residuals={}, error=repr(e))
        res = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        return res

    @app.post("/api/calibration_result")
    def calibration_result(body: dict):
        """Results pushed by scripts/hw_calibrate.py (real or Mock)."""
        gw.publish(S.CalibrationResult(name=str(body.get("name", "")), ok=bool(body.get("ok")),
                                       residuals=dict(body.get("residuals") or {}), values=dict(body.get("values") or {}),
                                       source=str(body.get("source", "real"))))
        return {"ok": True}

    @app.get("/api/label/frames")
    def label_frames():
        d = ROOT / "data" / "real_frames"
        return sorted(p.name for p in d.glob("*.jpg")) if d.exists() else []

    @app.get("/api/label/frame/{name}")
    def label_frame(name: str):
        f = _safe(ROOT / "data" / "real_frames", name)
        return FileResponse(f, media_type="image/jpeg") if f else JSONResponse({"error": "no such frame"}, 404)

    @app.post("/api/label")
    def label(body: dict):
        d = ROOT / "data" / "real_labels"
        d.mkdir(parents=True, exist_ok=True)
        (d / (Path(str(body["frame"])).stem + ".json")).write_text(json.dumps(body, indent=1), encoding="utf-8")
        return {"ok": True, "n": len(list(d.glob("*.json")))}

    # ------------------------------------------------------------------ frontend (last: catch-all for client routes)
    @app.get("/{path:path}")
    def index(path: str = ""):
        if path.startswith(("api/", "ws")):
            return JSONResponse({"error": "not found"}, 404)
        f = _safe(DIST, path) if path else None
        if f is not None and f.is_file():
            return FileResponse(f)
        f = DIST / "index.html"
        if f.exists():
            return FileResponse(f, headers={"Cache-Control": "no-cache"})
        return HTMLResponse("<h2>VISOR Mission Control</h2><p>Frontend not built: cd visor/app/frontend, npm run build</p>")

    return app
