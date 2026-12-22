"""Mission Control v4 in a real browser (GPU, 1920x1080) while episodes run one after another.

    python scripts/bench_app_v4.py                          -> results/v4/perf/app_<mode>.json   (25 s per workspace)
    python scripts/bench_app_v4.py --throttle 4             -> results/v4/perf/app_<mode>_cpu4x.json   (CPU slowed 4 times)
    python scripts/bench_app_v4.py --soak 30 --camera-mode overhead_only   -> results/v4/perf/soak_<mode>.json  (one row per minute)

Starts and stops its own app. Nothing else heavy may run at the same time.
"""
import argparse
import json
import statistics as st
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PROBE = """
window.__p={f:[],long:[],age:[]};
(()=>{let l=performance.now();const r=t=>{const p=window.__p;p.f.push(t-l);l=t;requestAnimationFrame(r);
 const v=window.__visor&&window.__visor.live;if(v&&v.latest){const s=v.sample();if(s){const a=performance.timeOrigin+performance.now()-v.latest.wall*1000+1000*(v.latest.t-s.t);if(a>-50&&a<5000)p.age.push(a)}}};requestAnimationFrame(r);
new PerformanceObserver(x=>{for(const e of x.getEntries())window.__p.long.push(e.duration)}).observe({entryTypes:['longtask']});})();
"""
TAKE = "(()=>{const p=window.__p,l=window.__visor.live,r={f:p.f,long:p.long,age:p.age,n:l.stateCount,link:window.__visor.ui.getState?window.__visor.ui.getState().link:window.__visor.ui.link};window.__p={f:[],long:[],age:[]};return r})()"


def pct(x, p):
    x = sorted(x)
    return round(float(x[min(len(x) - 1, int(p / 100 * len(x)))]), 2) if x else None


def fps(frames):
    f = [x for x in frames[2:] if x > 0]
    return dict(ui_fps_median=round(1000 / st.median(f), 1), ui_fps_p5=round(1000 / pct(f, 95), 1),
                frames_over_33ms_pct=round(100 * sum(x > 33.4 for x in f) / len(f), 2)) if f else {}


def api(port, path, body=None):
    q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None,
                               headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(q, timeout=10).read())


def rss(proc):
    n = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            n += p.memory_info().rss
        except psutil.Error:
            pass
    return round(n / 1e6)


_CPU: dict = {}


def cpu(proc) -> float:
    """CPU of the app and all its processes since the last call, in percent of one core."""
    n = 0.0
    for p in [proc] + proc.children(recursive=True):
        try:
            n += _CPU.setdefault(p.pid, p).cpu_percent()
        except psutil.Error:
            pass
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--throttle", type=float, default=1)
    ap.add_argument("--soak", type=float, default=0, help="minutes")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--workspaces", nargs="*", default=["operate", "twin", "planner", "telemetry"])
    ap.add_argument("--camera-mode", dest="mode", choices=["overhead_wrist", "overhead_only"], default="overhead_wrist")
    ap.add_argument("--out-dir", dest="out_dir", default="results/v4/perf", help="v5: results/v5/perf")
    ap.add_argument("--rotate", action="store_true", help="v5: open another workspace every minute of the soak")
    a = ap.parse_args()
    out = ROOT / a.out_dir / (f"soak_{a.mode}.json" if a.soak else f"app_{a.mode}_cpu{a.throttle:g}x.json" if a.throttle != 1 else f"app_{a.mode}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    app = subprocess.Popen([sys.executable, "-m", "visor.app", "--headless", "--port", str(a.port), "--camera-mode", a.mode], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ps, errors = psutil.Process(app.pid), []
    try:
        for _ in range(90):
            try:
                if api(a.port, "/api/status")["state"] not in ("booting",):
                    break
            except Exception:
                pass
            time.sleep(1)
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport=dict(width=1920, height=1080))
            pg.on("console", lambda m: errors.append(m.text[:200]) if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append("pageerror " + str(e)[:200]))
            closes = []
            pg.on("websocket", lambda w: w.on("close", lambda *_: closes.append(time.time())))
            pg.add_init_script(PROBE)
            pg.goto(f"http://127.0.0.1:{a.port}/#operate")
            pg.wait_for_function("window.__visor && window.__visor.live", timeout=30000)
            gpu = pg.evaluate("(()=>{const g=document.createElement('canvas').getContext('webgl2');const e=g.getExtension('WEBGL_debug_renderer_info');return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):''})()")
            cdp = pg.context.new_cdp_session(pg)
            cdp.send("Performance.enable")
            if a.throttle != 1:
                cdp.send("Emulation.setCPUThrottlingRate", dict(rate=a.throttle))
            heap = lambda: round({m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}["JSHeapUsedSize"] / 1e6, 1)  # noqa: E731
            print(api(a.port, "/api/control", dict(cmd="start", source="sim", condition="combined", seed=990005, mode="full")))
            api(a.port, "/api/control", dict(cmd="autoplay", value=True))
            time.sleep(12)
            cpu(ps)
            res = dict(camera_mode=a.mode, gpu=gpu, throttle=a.throttle, viewport="1920x1080")
            if a.soak:
                rows, runs, t0 = [], set(), time.time()
                pg.evaluate(TAKE)
                while time.time() - t0 < 60 * a.soak:
                    end = time.time() + 60
                    if a.rotate:
                        page = a.workspaces[len(rows) % len(a.workspaces)]
                        pg.evaluate("(w) => { location.hash = w }", page)
                        pg.wait_for_timeout(1500)
                        pg.evaluate(TAKE)
                    seen = []
                    while time.time() < end:
                        pg.wait_for_timeout(2000)
                        s = api(a.port, "/api/status")
                        runs.add(s.get("run_id"))
                        seen.append(s)
                    d, pf = pg.evaluate(TAKE), [s["perf"] for s in seen if s["state"] == "running"]
                    cdp.send("HeapProfiler.collectGarbage")
                    rows.append(dict(minute=len(rows) + 1, workspace=page if a.rotate else "operate", **fps(d["f"]), data_age_ms_p95=pct(d["age"], 95), js_heap_MB=heap(), app_rss_MB=rss(ps),
                                     real_time_factor=round(st.mean(x["rtf"] for x in pf), 3) if pf else None,
                                     decision_ms_mean=round(st.mean(x["latency_mean"] for x in pf if x.get("latency_mean")), 1) if pf else None,
                                     camera_fps={c: round(st.mean(x["camera_fps"][c] for x in pf if c in (x.get("camera_fps") or {})), 1) for c in (pf[-1].get("camera_fps") or {})} if pf else None,
                                     modes=sorted({x.get("camera_mode") for x in seen}), cpu_percent=round(cpu(ps), 1),
                                     episodes=len(runs), restarts=sum((seen[-1]["perf"].get("restarts") or {}).values())))
                    print(rows[-1], flush=True)
                res.update(minutes=a.soak, episodes=len(runs), rows=rows)
            else:
                res["workspaces"] = {}
                tot, F, A = None, [], []
                for w in a.workspaces:
                    pg.evaluate("(w) => { location.hash = w }", w)
                    pg.wait_for_timeout(3000)
                    pg.evaluate(TAKE)
                    t0, n0, pf = time.time(), pg.evaluate("window.__visor.live.stateCount"), []
                    while time.time() - t0 < a.seconds:
                        pg.wait_for_timeout(1000)
                        s = api(a.port, "/api/status")
                        if s["state"] == "running":
                            pf.append(s["perf"])
                    d, dt = pg.evaluate(TAKE), time.time() - t0
                    F += d["f"][2:]
                    A += d["age"]
                    res["workspaces"][w] = dict(**fps(d["f"]), cpu_percent=round(cpu(ps), 1), decision_ms_p95=pf[-1].get("latency_p95") if pf else None, long_tasks=len(d["long"]), long_task_ms_total=round(sum(d["long"])),
                                                states_per_s=round((d["n"] - n0) / dt, 1), data_age_ms_p50_p95=[pct(d["age"], 50), pct(d["age"], 95)],
                                                real_time_factor=round(st.mean(x["rtf"] for x in pf), 3) if pf else None,
                                                camera_fps=pf[-1].get("camera_fps") if pf else None, decision_ms_mean=pf[-1].get("latency_mean") if pf else None)
                    print(w, res["workspaces"][w], flush=True)
                W = res["workspaces"].values()
                res.update(**fps([0, 0] + F), data_age_ms_p50_p95=[pct(A, 50), pct(A, 95)],
                           sim_realtime_factor=round(st.mean(x["real_time_factor"] for x in W if x["real_time_factor"]), 3), js_heap_MB=heap(), app_rss_MB=rss(ps))
            res.update(console_errors=errors, websocket_closed=len(closes))
            b.close()
        out.write_text(json.dumps(res, indent=1))
        print({k: v for k, v in res.items() if k not in ("rows", "workspaces")})
    finally:
        for c in ps.children(recursive=True) + [ps]:
            try:
                c.kill()
            except psutil.Error:
                pass


if __name__ == "__main__":
    main()
