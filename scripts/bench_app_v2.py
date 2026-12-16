"""Baseline app metrics of Mission Control v2 (Stage 0): UI fps, long tasks, WebSocket and camera rates, sim real-time
factor with the app open. Writes results/v3/perf/baseline/app_v2.json + screenshot + chrome trace.

    python scripts/bench_app_v2.py [--seconds 25]
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PROBE = """
window.__p={f:[],long:[],ws:{},bytes:0,js:[],lag:[]};
(()=>{let l=performance.now();const r=t=>{window.__p.f.push(t-l);l=t;requestAnimationFrame(r)};requestAnimationFrame(r);
new PerformanceObserver(x=>{for(const e of x.getEntries())window.__p.long.push(e.duration)}).observe({entryTypes:['longtask']});
const W=window.WebSocket;window.WebSocket=function(...a){const s=new W(...a);s.addEventListener('message',e=>{
 const d=e.data;window.__p.bytes+=(d.length||d.byteLength||0);try{const m=JSON.parse(d);
 const k=m.type+(m.camera?':'+m.camera:'');window.__p.ws[k]=(window.__p.ws[k]||0)+1;
 if(m.type==='joint_state'){window.__p.js.push([performance.now(),m.t]);window.__p.lag.push(Date.now()-m.wall*1000)}}catch(_){}});return s};
Object.assign(window.WebSocket,W);window.WebSocket.prototype=W.prototype;})();
"""


def pct(x, p):
    x = sorted(x)
    return round(x[min(len(x) - 1, int(p / 100 * len(x)))], 2) if x else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--port", type=int, default=8799)
    a = ap.parse_args()
    out = ROOT / "results/v3/perf/baseline"
    srv = subprocess.Popen([sys.executable, "-c",
                            "import uvicorn;from visor.app.server import create_app;"
                            f"uvicorn.run(create_app(),host='127.0.0.1',port={a.port},log_level='warning')"], cwd=ROOT)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/api/status", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport=dict(width=1920, height=1080))
            pg.add_init_script(PROBE)
            pg.goto(f"http://127.0.0.1:{a.port}/")
            pg.wait_for_timeout(3000)
            gpu = pg.evaluate("()=>{const g=document.createElement('canvas').getContext('webgl2');"
                              "const e=g.getExtension('WEBGL_debug_renderer_info');"
                              "return e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):'?'}")
            pg.evaluate("fetch('/api/control',{method:'POST',headers:{'content-type':'application/json'},"
                        "body:JSON.stringify({cmd:'start',source:'sim',condition:'combined',seed:850900})})")
            pg.wait_for_timeout(12000)
            pg.evaluate("Object.assign(window.__p,{f:[],long:[],ws:{},bytes:0,js:[],lag:[]})")
            t = time.time()
            pg.wait_for_timeout(int(1000 * a.seconds))
            T = time.time() - t
            d = pg.evaluate("window.__p")
            pg.screenshot(path=str(out / "app_v2.png"))
            b.close()
        js, gaps = d["js"], []
        gaps = [js[i + 1][0] - js[i][0] for i in range(len(js) - 1)]
        rtf = (js[-1][1] - js[0][1]) / ((js[-1][0] - js[0][0]) / 1000) if len(js) > 2 else None
        fps = [1000 / max(f, 0.1) for f in d["f"]]
        r = dict(gpu=gpu, seconds=round(T, 1), ui_fps_median=pct(fps, 50), ui_fps_p5=pct(fps, 5),
                 long_tasks=len(d["long"]), long_task_ms_total=round(sum(d["long"]), 1),
                 ws_messages_per_s={k: round(v / T, 2) for k, v in d["ws"].items()}, ws_kB_per_s=round(d["bytes"] / T / 1000, 1),
                 sim_realtime_factor=round(rtf, 3) if rtf else None,
                 joint_update_gap_ms=dict(p50=pct(gaps, 50), p95=pct(gaps, 95), max=pct(gaps, 100)),
                 telemetry_lag_ms=dict(p50=pct(d["lag"], 50), p95=pct(d["lag"], 95)))
        (out / "app_v2.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
