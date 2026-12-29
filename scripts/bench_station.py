"""How fast is the real arm's code path, and how old is what Mission Control shows? Measured on the emulated arm
(tests/emulated_arm.py: hidden simulated world behind the real station, wall-clock servo bus and cameras). Nothing physical is opened.

    python scripts/bench_station.py --speed medium --runs 2 --out results/v5/perf/station_after.json

``display``: age of a message when a window receives it. ``decision_ms``: from the planner's choice to the window."""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rq(port, path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=20))


def until(port, f, timeout):
    t0, s = time.time(), {}
    while time.time() - t0 < timeout:
        try:
            s = rq(port, "/api/status")
            if s.get("station") and f(s):
                return s
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError(json.dumps({k: s.get(k) for k in ("state", "message", "station")}))


class Window(threading.Thread):
    """Stands in for the browser: receives both streams and notes how old every message is."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port, self.log, self.on = port, [], False

    def run(self):
        asyncio.run(self.main())

    async def main(self):
        import msgpack
        import websockets

        async def one(path):
            async with websockets.connect(f"ws://127.0.0.1:{self.port}{path}", max_size=None) as s:
                async for b in s:
                    now = time.time()
                    if not self.on:
                        continue
                    m = msgpack.unpackb(b, raw=False)
                    self.log.append((m.get("type"), m.get("camera", ""), now, m.get("wall"), (m.get("timing") or {}).get("made")))
        await asyncio.gather(one("/ws"), one("/ws/frames"))


def stats(x):
    x = np.asarray(x, float)
    return dict(n=len(x), median=round(float(np.median(x)), 1), p95=round(float(np.percentile(x, 95)), 1), max=round(float(x.max()), 1)) if len(x) else None


def browser(port):
    """The real page, drawn on the graphics card like the program's own window."""
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    b = pw.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
    g = b.new_context(viewport=dict(width=1600, height=900)).new_page()
    g.goto(f"http://127.0.0.1:{port}/#/operate")
    g.wait_for_function("window.__twin && window.__twin.ready", timeout=30000)
    g.keyboard.press("Escape")
    return pw, g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", default="medium")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--camera-mode", default="overhead_wrist")
    ap.add_argument("--port", type=int, default=8831)
    ap.add_argument("--out", default="")
    ap.add_argument("--browser", action="store_true", help="with the real page open on Operate, as in a demo (needs playwright)")
    a = ap.parse_args()
    d = Path(tempfile.mkdtemp(prefix="visor_bench_"))
    log = open(d / "station.log", "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "tests/emulated_arm.py", "--folder", str(d), "--port", str(a.port), "--camera-mode", a.camera_mode, "--all-speeds"],
                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    try:
        until(a.port, lambda s: s["station"]["ready"], 120)
        w = Window(a.port)
        w.start()
        page = browser(a.port) if a.browser else None
        for k in range(a.runs):
            if k:
                rq(a.port + 1, "/", dict(place=940000 + k))
            until(a.port, lambda s: s["station"]["phase"] == "placing" and s["station"]["ready"], 60)
            w.log.clear()
            r = rq(a.port, "/api/control", dict(cmd="start", speed=a.speed, confirm="MOVE"))
            assert r["ok"], r
            until(a.port, lambda s: s["state"] == "running", 30)
            w.on = True
            s = until(a.port, lambda s: s["station"]["phase"] == "placing", 400)
            w.on = False
            L = list(w.log)
            age = lambda ty, cam="": [1000 * (x[2] - x[3]) for x in L if x[0] == ty and x[1] == cam and x[3]]
            st = [x[2] for x in L if x[0] == "state"]
            row = json.loads(sorted((d / "results" / "real").glob("*.json"))[-1].read_text(encoding="utf-8"))["episodes"][0]
            dec = [x[4] for x in L if x[0] == "decision" and x[4]]
            row = dict({q: row.get(q) for q in ("seed", "speed", "success", "cubes_correct", "aborted", "sim_time_s", "plan_steps", "latency_mean_ms", "safety", "guard")},
                       decision_period_s=round(float(np.median(np.diff(dec))), 3) if len(dec) > 2 else None, hands=rq(a.port + 1, "/", {})["sorted"],
                       display=dict(state_ms=stats(age("state")), state_hz=round(len(st) / (st[-1] - st[0]), 1), state_gap_ms=stats(1000 * np.diff(st)), overhead_ms=stats(age("frame", "overhead")),
                                    wrist_ms=stats(age("frame", "wrist")), decision_ms=stats([1000 * (x[2] - x[4]) for x in L if x[0] == "decision" and x[4]])))
            t = sorted((d / "logs").glob("*/telemetry.jsonl"))[-1]
            D = [json.loads(q) for q in open(t, encoding="utf-8") if '"type":"decision"' in q]
            row["pause_ms"], row["observe_ms"], row["plan_ms"] = (stats([x["timing"][q] for x in D[1:]]) for q in ("pause", "observe", "plan"))
            if page:
                row["page"] = page[1].evaluate("() => { const f = (x) => { const s = x.slice(-600).sort((a, b) => a - b); return [s[s.length >> 1], s[Math.floor(s.length * 0.95)]].map(Math.round); };"
                                               " return { fps: __visor.ui.getState().fps, late_ms: f(__visor.live.delays), gap_ms: f(__visor.live.gaps) }; }")
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        if a.browser and "page" in locals() and page:
            page[0].stop()
        p.kill()
        log.close()
        print("log:", d / "station.log")
    if a.out:
        (ROOT / a.out).write_text(json.dumps(dict(args=vars(a), runs=rows), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
