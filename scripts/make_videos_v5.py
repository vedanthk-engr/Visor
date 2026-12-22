"""Demo videos of Mission Control v5: the real app in a browser, 1920x1080, 30 pictures per second.

    python scripts/make_videos_v5.py [--only judge_mode theatre whatif safety_intrusion operate_wrist]

  outputs/demo_v5_operate_wrist.mp4     a whole `combined` scene in Operate, both cameras (simulation)
  outputs/demo_v5_theatre.mp4           the Imagination Theatre during a scene (simulation)
  outputs/demo_v5_whatif.mp4            What-If Explorer: one past decision, every option simulated from the same state
  outputs/demo_v5_safety_intrusion.mp4  Mock rig: a synthetic hand reaches in, the arm holds, the operator confirms, it goes on
  outputs/demo_v5_judge_mode.mp4        Mock rig: Judge Mode with a mock operator, first units of a session
Scenes come from the validation, demo and practice ranges, never from the test ranges. Nothing is cut or sped up. The hand in
the safety video is drawn into the camera picture; no arm is involved in any of these videos.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_videos_v4 import Recorder  # noqa: E402

OUT = ROOT / "outputs"
NAMES = ["operate_wrist", "theatre", "whatif", "safety_intrusion", "judge_mode"]


def kill(p) -> None:
    import psutil
    try:
        ps = psutil.Process(p.pid)
    except psutil.Error:
        return
    for c in ps.children(recursive=True) + [ps]:
        try:
            c.kill()
        except psutil.Error:
            pass


class Site:
    def __init__(self, port: int, args: list[str]):
        self.base = f"http://127.0.0.1:{port}"
        self.guard, self.counts = "scripts/run_real.py" in args, None
        self.log = open(OUT / "demo_v5.log", "a", encoding="utf-8")
        self.p = subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=self.log, stderr=self.log)

    def api(self, path, **body):
        q = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body else None, headers={"content-type": "application/json"})
        return json.loads(urllib.request.urlopen(q, timeout=10).read())

    def until(self, f, limit=90) -> bool:
        t = time.time()
        while time.time() - t < limit:
            try:
                if f(self.api("/api/status")):
                    return True
            except OSError:
                if self.p.poll() is not None:
                    raise SystemExit("the program stopped, see outputs/demo_v5.log")
            time.sleep(0.2)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=NAMES, choices=NAMES)
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--seed", type=int, default=990005)
    a = ap.parse_args()
    info = {}
    f = OUT / "demo_v5_summary.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])

        def page(site, ws, settle=4000):
            g = b.new_page(viewport=dict(width=1920, height=1080))
            g.add_init_script("localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
            g.goto(f"{site.base}/#{ws}")
            g.wait_for_function("window.__visor && window.__visor.live", timeout=30000)
            g.wait_for_timeout(settle)
            return g

        def record(g, name):
            r = Recorder(g, OUT / f"demo_v5_{name}.mp4")
            r.start()
            return r

        def finish(site, g, limit=120):
            t, s = time.time(), {}
            while time.time() - t < limit:
                try:
                    s = site.api("/api/status")
                    if site.guard:
                        site.counts = site.api("/api/guard").get("counts") or site.counts
                except OSError:                              # run_real.py ends with its last episode
                    break
                if s["state"] in ("done", "error", "estop"):
                    break
                g.wait_for_timeout(200)
            g.wait_for_timeout(1500 if site.guard else 2500)
            return dict(result=s["message"], seed=s["seed"], condition=s["condition"], source=s["source"], camera_mode=s.get("camera_mode"))

        if {"operate_wrist", "theatre", "whatif"} & set(a.only):
            s = Site(a.port, ["-m", "visor.app", "--headless", "--port", str(a.port), "--camera-mode", "overhead_wrist"])
            try:
                s.until(lambda x: x["state"] != "booting")
                for name, ws, seed in (("operate_wrist", "operate", a.seed), ("theatre", "theatre?solo=1", a.seed + 10)):
                    if name in a.only:
                        g = page(s, ws)
                        r = record(g, name)
                        s.api("/api/control", cmd="start", source="sim", condition="combined", seed=seed, mode="full")
                        g.wait_for_timeout(1500)
                        res = finish(s, g)
                        info[name] = dict(r.stop(), **res)
                        g.close()
                if "whatif" in a.only:
                    g = page(s, "whatif")
                    r = record(g, "whatif")
                    g.wait_for_timeout(1500)
                    g.get_by_test_id("wi-seed").fill("1300021")
                    g.wait_for_timeout(700)
                    g.get_by_test_id("wi-step").fill("4")
                    g.wait_for_timeout(700)
                    g.get_by_test_id("wi-run").click()
                    g.wait_for_function("(document.querySelector('.wi-head h2')?.innerText || '').includes('1300021')", timeout=240000)
                    g.wait_for_timeout(3000)
                    n = g.get_by_test_id("wi-card").count()
                    for i in range(n):
                        g.get_by_test_id("wi-card").nth(i).hover()
                        g.wait_for_timeout(1800)
                    info["whatif"] = dict(r.stop(), seed=1300021, options=n)
                    g.close()
            finally:
                kill(s.p)
        if "safety_intrusion" in a.only:
            s = Site(a.port + 1, ["scripts/run_real.py", "--backend", "mock", "--real", "--slow", "--app", "--port", str(a.port + 1), "--camera-mode", "overhead_wrist",
                                  "--seed", "1300700", "--demo-hand", "17", "5"])
            try:
                s.until(lambda x: x["state"] == "running")
                g = page(s, "operate", 500)
                r = record(g, "safety_intrusion")
                g.get_by_test_id("hold").wait_for(timeout=90000)
                t0 = time.time()
                g.wait_for_function("!document.querySelector('[data-testid=hold-confirm]').disabled", timeout=60000)
                g.wait_for_timeout(1500)
                g.get_by_test_id("hold-confirm").click()
                g.get_by_test_id("hold").wait_for(state="detached", timeout=20000)
                held = round(time.time() - t0, 1)
                res = finish(s, g)
                info["safety_intrusion"] = dict(r.stop(), held_wall_s=held, counts=s.counts, **res)
                g.close()
            finally:
                kill(s.p)
        if "judge_mode" in a.only:
            s = Site(a.port + 2, ["scripts/judge_mode.py", "--backend", "mock", "--camera-mode", "overhead_wrist", "--protocol", "ps_official", "--n-standard", "2", "--n-changed", "0",
                                  "--n-ablation", "0", "--session", f"demo_video_{int(time.time())}", "--sheets", "none", "--app", "--port", str(a.port + 2), "--no-video", "--realtime"])
            try:
                s.until(lambda x: x["state"] != "booting")
                g = page(s, "judge", 1500)
                r = record(g, "judge_mode")
                t = time.time()
                while s.p.poll() is None and time.time() - t < 240:
                    g.wait_for_timeout(500)
                g.wait_for_timeout(1000)
                info["judge_mode"] = r.stop()
                g.close()
            finally:
                kill(s.p)
        b.close()
    f = OUT / "demo_v5_summary.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(dict(old, **info), indent=1))


if __name__ == "__main__":
    main()
