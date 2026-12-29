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
import sys
import struct
import time
from urllib.parse import urlsplit
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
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
    """Every result table of v1 to v5, straight from disk (nothing in the UI is typed in by hand)."""
    out: dict = {}
    for ver in ("v1", "v2", "v3", "v4", "v5"):
        d = ROOT / "results" / ver
        if not d.exists():
            continue
        r: dict = {p.stem: read_json(p) for p in sorted(d.glob("*.json"))
                   if p.stat().st_size < (60_000 if ver != "v5" else 250_000)}              # per-decision dumps (MBs) stay on disk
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

    from visor.app import engines

    def do(b: dict) -> dict:
        return engines.ask(gw, b) if b.get("cmd") in ("engine", "tool", "quit") else gw.command(b)

    def arm_busy() -> bool:
        """The real arm is in a run: nothing else may take computing time from its planner."""
        st = getattr(gw, "station", None)
        return st is not None and st.source == "real" and st._pushed.get("phase") in ("countdown", "running", "parking")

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
    async def control(body: dict, request: Request):
        if foreign(request):
            return JSONResponse(dict(ok=False, error="Commands are accepted from this window only."), 403)
        return JSONResponse(do(body))

    seen: dict = dict(raw=None, d={})

    @app.get("/api/mirror")
    def mirror():
        """Pose of the arm and the objects as shown in the twin, for scripts/arm_viewer.py (MuJoCo's own window)."""
        r = gw.sv.ring.latest()
        if r is None:
            return dict(state=gw.status["state"])
        raw = gw.keep.get("decision") if gw.status["state"] == "running" else None
        if raw is not seen["raw"]:                          # the viewer asks many times a second: decode a decision once
            seen.update(raw=raw, d=wire.dec.decode(raw) if raw is not None else {})
        d = seen["d"]
        return dict(state=gw.status["state"], qpos=r["qpos"].tolist(), base=r["base"].tolist(), bins=r["bins"].tolist(), chosen=d.get("chosen"),
                    futures=[dict(id=f.get("candidate_id"), path=f.get("gripper_traj", []), cubes=(f.get("cube_traj") or [[]])[-1]) for f in d.get("futures", [])])

    @app.get("/api/guard")
    def guard_status():
        """Exclusion zone, stop devices, speed profile and stop/hold counters of a hardware or Mock run."""
        g = getattr(gw, "guard", None)
        return dict(active=False) if g is None else dict(g.status(), active=True)

    @app.post("/api/guard/confirm")
    def guard_confirm(request: Request):
        if foreign(request):
            return JSONResponse(dict(ok=False, error="Commands are accepted from this window only."), 403)
        g = getattr(gw, "guard", None)
        if g is None:
            return JSONResponse(dict(ok=False, error="No hardware or Mock run is connected."), 409)
        if not g.request_confirm():
            return JSONResponse(dict(ok=False, error="Not yet: the workspace has to be clear for one second first."), 409)
        return dict(ok=True)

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

    def foreign(sock) -> bool:
        """A page of another site must not reach the commands: this window can start a real arm."""
        o = sock.headers.get("origin")
        return bool(o) and urlsplit(o).hostname not in ("127.0.0.1", "localhost")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        if foreign(sock):
            await sock.close(1008)
            return
        await sock.accept()
        c = Client()
        for b in gw.hello():
            c.offer(None, b)

        def on_cmd(body):
            if body.get("cmd") == "ping":             # clock offset and round-trip measurement
                c.offer(None, wire.enc.encode(dict(type="pong", id=body.get("id"), wall=time.time())))
                return
            res = do(body)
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
        """Speed measurements of v3, v4 and v5 by file name (the newest version wins when two have the same name)."""
        return {str(p.relative_to(d)).replace("\\", "/"): read_json(p) for d in (ROOT / "results" / v / "perf" for v in ("v3", "v4", "v5"))
                for p in sorted(d.rglob("*.json")) if "speedscope" not in p.name and p.stat().st_size < 500_000}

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
        return dict(version="VISOR v5", commit=git_commit()[:10], python=platform.python_version(), mujoco=ver("mujoco"), torch=ver("torch"),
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
        allowed = {"report": next((r for r in ("outputs/report_v5.html", "outputs/report_v4.html") if (ROOT / r).exists()), "outputs/report_v3.html"), "pitch": "PITCH_NOTES.md", "readme": "README.md",
                   "decisions": "DECISIONS.md", "architecture": "docs/ARCHITECTURE_V5.md"}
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

    # ------------------------------------------------------------------ which port is the arm, which camera is which
    @app.get("/api/devices")
    def devices():
        """USB ports and cameras, what is used now and what the operator chose (names only: nothing is opened)."""
        from visor.hw import devices as D
        return dict(D.overview(cfg.get("hw", {})), connected=gw.status.get("source") == "real", can_connect=engines.info() is not None)

    @app.post("/api/devices")
    def devices_choose(body: dict, request: Request):
        """{port, overhead, wrist}: "auto" or a port name / camera number. It counts from the next connection."""
        from visor.hw import devices as D
        if foreign(request) or arm_busy():
            return JSONResponse(dict(ok=False, error="Not while the arm is running."), 409)
        try:
            return dict(D.choose(cfg.get("hw", {}), body), ok=True)
        except (D.DeviceError, ValueError) as e:
            return JSONResponse(dict(ok=False, error=str(e)), 409)

    @app.post("/api/devices/picture/{index}")
    def devices_picture(index: int, request: Request):
        """What camera ``index`` sees now, so that the operator can tell them apart."""
        import subprocess
        import tempfile

        from fastapi.responses import Response

        from visor.hw import devices as D
        if foreign(request) or arm_busy():
            return JSONResponse(dict(ok=False, error="Not while the arm is running."), 409)
        if gw.status.get("source") == "real":               # the station has it open: show its own picture
            o = D.overview(cfg.get("hw", {}))
            role = next((r for r in D.ROLES if o[r]["index"] == index and gw.frames.get(r)), None)
            if role:
                return Response(gw.frames[role], media_type="image/jpeg")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            f = Path(t) / "shot.jpg"
            try:
                code = subprocess.run([sys.executable, "-m", "visor.hw.devices", "--shot", str(index), str(f)], cwd=str(ROOT), timeout=20,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            except subprocess.TimeoutExpired:
                code = 1
            if code or not f.exists():
                return JSONResponse(dict(ok=False, error="No picture from this camera. Another program may be using it."), 409)
            return Response(f.read_bytes(), media_type="image/jpeg")

    @app.get("/api/tools")
    def tools():
        """Tools for the real arm: Mission Control closes the arm, runs them in a console window and connects again."""
        return dict(tools=[dict(id=t["id"], name=t["name"], what=t["what"]) for t in engines.TOOLS], available=engines.info() is not None)

    report = dict(p=None, log="")

    @app.get("/api/report")
    def report_state():
        p, f = report["p"], ROOT / "judge_pack" / "INDEX.html"
        return dict(busy=p is not None and p.poll() is None, code=None if p is None else p.poll(), made=f.stat().st_mtime if f.exists() else None)

    @app.post("/api/report")
    def report_make(request: Request):
        """Report and judge pack from every result on disk (scripts/make_report_v5.py --pack judge_pack)."""
        import subprocess
        if foreign(request) or arm_busy():
            return JSONResponse(dict(ok=False, error="Not while the arm is running."), 409)
        if report["p"] is None or report["p"].poll() is not None:
            report["p"] = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "make_report_v5.py"), "--pack", "judge_pack"], cwd=str(ROOT))
        return dict(ok=True)

    @app.post("/api/open/{what}")
    def open_file(what: str, request: Request):
        """Finished documents open in the browser, next to this window."""
        import webbrowser
        f = dict(pack=ROOT / "judge_pack" / "INDEX.html", report=ROOT / "outputs" / "report_v5.html").get(what)
        if foreign(request) or f is None or not f.exists():
            return JSONResponse(dict(ok=False, error="Not made yet."), 404)
        webbrowser.open(f.as_uri())
        return dict(ok=True)

    @app.get("/api/wizard")
    def wizard_steps():
        from visor.hw.wizard import STEPS
        return dict(steps=STEPS)

    @app.post("/api/wizard/{step}")
    def wizard_step(step: str):
        """One bring-up wizard step on the Mock rig (the real rig: the step's command, typed confirmation)."""
        from visor.hw.wizard import run_mock
        if arm_busy():
            return dict(name=step, ok=False, residuals={}, error="Not while the arm is running.")
        try:
            res = run_mock(step, cfg.get("camera_mode", "overhead_wrist"))
        except Exception as e:  # report, never crash the app
            res = dict(name=step, ok=False, residuals={}, error=repr(e))
        res = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        return res

    @app.get("/api/preflight")
    def preflight_latest():
        """The newest pre-flight result (scripts/preflight.py writes it; the real rig's run is the one that counts)."""
        p = ROOT / "results" / "v5" / "preflight" / "latest.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else dict(verdict="none", checks=[])

    @app.post("/api/preflight/run")
    def preflight_run(body: dict | None = None):
        """Run the pre-flight on the Mock rig (read-only; the real rig: scripts/preflight.py --real on the robot laptop).
        ``inject`` rehearses a fault (camera_unplugged, wrist_unplugged, stale_calibration, wrong_checkpoint, hot_servo)."""
        import subprocess
        body = body or {}
        if getattr(gw, "station", None) is not None and not body.get("inject"):
            res = gw.station.preflight()                   # the rig this window is connected to
            return json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        if arm_busy():
            return dict(verdict="error", checks=[], error="Not while the arm is running.")
        args = [sys.executable, str(ROOT / "scripts" / "preflight.py"), "--json", "--camera-mode", str(body.get("mode") or cfg.get("camera_mode", "overhead_wrist"))]
        if body.get("inject"):
            args += ["--inject", str(body["inject"])]
        try:
            r = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            return dict(verdict="error", checks=[], error="pre-flight took longer than 4 minutes")
        k = r.stdout.find("{\n")                     # the JSON block printed last (log lines come before it)
        out = r.stdout[k:] if k >= 0 else ""
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            return dict(verdict="error", checks=[], error=(r.stderr or r.stdout)[-800:])

    @app.get("/api/realdata")
    def realdata():
        """Real (or Mock) data, its fine-tunes, the freezes and the arm runs, for the Real Data workspace (read-only)."""
        def rd(p):
            try:
                return json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:
                return None
        sets = []
        for kind in ("real", "real_mock"):
            for d in sorted((ROOT / "data" / kind).glob("*")):
                if d.is_dir():
                    eps = sorted(d.glob("ep_*.npz"))
                    meta = rd(d / "dataset.json") or {}
                    sets.append(dict(source="real" if kind == "real" else "mock", camera_mode=d.name, episodes=len(eps),
                                     mb=round(sum(p.stat().st_size for p in eps) / 1e6, 1),
                                     updated=time.strftime("%F %H:%M", time.localtime(max((p.stat().st_mtime for p in eps), default=0))) if eps else None,
                                     windows=meta.get("windows"), seeds=meta.get("seeds", [])[:3] if isinstance(meta.get("seeds"), list) else None))
        tunes = []
        for p in sorted((ROOT / "results" / "v5" / "real").glob("finetune_*.json"), reverse=True):
            d = rd(p) or {}
            pick = lambda s, k: {m: round(float((d.get(s) or {}).get(m, {}).get(k, float("nan"))), 2) for m in ("base", "finetune")}
            tunes.append(dict(name=p.stem, camera_mode=d.get("camera_mode"), backend=d.get("backend"), episodes=d.get("episodes"),
                              val_cube_h16=pick("val", "moving_cube_err_mm_h16"), test_cube_h16=pick("test", "moving_cube_err_mm_h16"),
                              closed_loop={k: (d.get("closed_loop") or {}).get(k) for k in ("base", "candidate")},
                              decision=d.get("decision"), minutes=d.get("total_minutes")))
        freezes = []
        for f in sorted((ROOT / "checkpoints" / "frozen").glob("real_*/freeze.json"), reverse=True):
            d = rd(f) or {}
            freezes.append(dict(name=d.get("name", f.parent.name), modes=d.get("modes"), created=d.get("created") or d.get("at"),
                                n_files=len(d.get("files") or {}), code_hash=d.get("code_hash")))
        active = rd(ROOT / "checkpoints" / "frozen" / "real_active.json")
        runs = []
        for p in sorted((ROOT / "results" / "v5" / "real").glob("2*_*.json"), reverse=True)[:20]:
            d = rd(p) or {}
            E, a = d.get("episodes") or [], d.get("args") or {}
            runs.append(dict(name=p.stem, backend=a.get("backend"), drive=a["speed"] if a.get("station") else "shadow" if a.get("shadow") else "slow" if a.get("slow") else "normal",
                             camera_mode=a.get("camera_mode"), episodes=len(E), success=sum(bool(e.get("success")) for e in E),
                             cubes=sum(int(e.get("cubes_correct") or 0) for e in E), fallbacks=sum(bool(e.get("fallback")) for e in E)))
        return dict(datasets=sets, finetunes=tunes, freezes=freezes, active=active, runs=runs)

    UNC = ROOT / "results" / "v5" / "uncertainty"

    @app.get("/api/uncertainty")
    def uncertainty_list():
        """Uncertainty heat-maps written by scripts/uncertainty_map.py (newest first)."""
        out = []
        for p in sorted(UNC.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (UNC / f"{p.stem}.png").exists():
                out.append(dict(name=p.stem, seed=d.get("seed"), camera_mode=d.get("camera_mode"), cube=d.get("cube"),
                                checkpoint=d.get("checkpoint"), cells=d.get("cells")))
        return dict(items=out)

    @app.get("/api/uncertainty/{name}.png")
    def uncertainty_png(name: str):
        p = (UNC / f"{name}.png").resolve()
        if p.parent != UNC.resolve() or not p.exists():
            return JSONResponse(dict(error="not found"), status_code=404)
        return FileResponse(p, media_type="image/png")

    WHATIF = ROOT / "results" / "v5" / "whatif"

    @app.get("/api/whatif")
    def whatif_list():
        """Saved What-If explorations (scripts/whatif.py writes them), newest first, without pictures."""
        out = []
        for p in sorted(WHATIF.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)[:60]:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            ch = next((r for r in d.get("rows", []) if r.get("chosen")), {})
            out.append(dict(name=p.stem, seed=d.get("seed"), condition=d.get("condition"), step=d.get("step"),
                            camera_mode=d.get("camera_mode"), n_candidates=d.get("n_candidates"), chosen=ch.get("label", "")))
        return dict(items=out)

    @app.get("/api/whatif/{name}")
    def whatif_get(name: str):
        p = WHATIF / f"{name}.json"
        if not p.exists() or p.parent != WHATIF:
            return JSONResponse(dict(error="not found"), status_code=404)
        return json.loads(p.read_text(encoding="utf-8"))

    @app.post("/api/whatif/run")
    def whatif_run(body: dict | None = None):
        """Re-simulate a scene to a decision and run the chosen action and its rivals from the same snapshot (sim only)."""
        import subprocess
        body = body or {}
        if arm_busy():
            return dict(error="Not while the arm is running: it needs the computer for itself.")
        try:
            seed, step = int(body.get("seed", 1300000)), max(1, int(body.get("step", 5)))
        except (TypeError, ValueError):
            return dict(error="seed and step must be whole numbers")
        cond = str(body.get("condition") or "standard")
        mode = str(body.get("mode") or cfg.get("camera_mode", "overhead_wrist"))
        if mode not in ("overhead_wrist", "overhead_only"):
            return dict(error="unknown camera mode")
        args = [sys.executable, str(ROOT / "scripts" / "whatif.py"), "--json", "--seed", str(seed), "--condition", cond,
                "--step", str(step), "--camera-mode", mode]
        try:
            r = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return dict(error="the exploration took longer than 5 minutes")
        line = [x for x in r.stdout.splitlines() if x.startswith("{")]
        if r.returncode != 0 or not line:
            return dict(error=(r.stderr or r.stdout)[-800:])
        return whatif_get(Path(json.loads(line[-1])["path"]).stem)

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
