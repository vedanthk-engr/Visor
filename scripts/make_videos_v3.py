"""Demo videos of Mission Control v3: the real app in a browser, 1920x1080, 30 frames per second, real time.

    python scripts/make_videos_v3.py [--only operate present disturbance twin]

  outputs/demo_v3_operate.mp4      a whole `combined` scene in Operate
  outputs/demo_v3_present.mp4      the Present story, scrolled from top to bottom
  outputs/demo_v3_disturbance.mp4  a cube pushed away during the grasp, the surprise and the recovery
  outputs/demo_v3_twin.mp4         the 3-D twin: overlays switched on and off, zoom to the gripper
Scenes come from the validation and demo ranges, never from the test range. Nothing is cut, sped up or staged.
"""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT, FPS = ROOT / "outputs", 30


class Recorder:
    """Chrome's screencast, resampled to a constant frame rate by each frame's own time stamp."""

    def __init__(self, page, path: Path):
        self.page, self.path, self.frames = page, path, []
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._on)

    def _on(self, e):
        self.frames.append((e["metadata"]["timestamp"], e["data"]))
        self.cdp.send("Page.screencastFrameAck", dict(sessionId=e["sessionId"]))

    def start(self):
        self.cdp.send("Page.startScreencast", dict(format="jpeg", quality=88, maxWidth=1920, maxHeight=1080, everyNthFrame=2))

    def stop(self):
        self.cdp.send("Page.stopScreencast")
        f = self.frames
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(FPS),
                              "-i", "-", "-vf", "scale=1920:1080,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                              "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        t0, n, i = f[0][0], int((f[-1][0] - f[0][0]) * FPS), 0
        for k in range(n):
            while i + 1 < len(f) and f[i + 1][0] <= t0 + k / FPS:
                i += 1
            p.stdin.write(base64.b64decode(f[i][1]))
        p.stdin.close()
        p.wait()
        info = dict(file=self.path.name, seconds=round(n / FPS, 1), captured_frames=len(f), captured_fps=round(len(f) / (f[-1][0] - t0), 1),
                    MB=round(self.path.stat().st_size / 1e6, 1))
        print(info, flush=True)
        return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["operate", "disturbance", "present", "twin"])
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--seed", type=int, default=990005)
    ap.add_argument("--disturb_seed", type=int, default=990000)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    def api(path, **body):
        q = urllib.request.Request(base + path, data=json.dumps(body).encode() if body else None, headers={"content-type": "application/json"})
        return json.loads(urllib.request.urlopen(q, timeout=10).read())
    app = subprocess.Popen([sys.executable, "-m", "visor.app", "--headless", "--port", str(a.port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = {}
    try:
        for _ in range(90):
            try:
                if api("/api/status")["state"] != "booting":
                    break
            except OSError:
                pass
            time.sleep(1)
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])

            def page(ws):
                g = b.new_page(viewport=dict(width=1920, height=1080))
                g.goto(f"{base}/#{ws}")
                g.wait_for_function("window.__visor && window.__visor.live", timeout=30000)
                g.wait_for_timeout(5000)
                return g

            def finish(g, limit=75):
                t = time.time()
                while time.time() - t < limit and api("/api/status")["state"] not in ("done", "error", "estop"):
                    g.wait_for_timeout(250)
                g.wait_for_timeout(2500)
                s = api("/api/status")
                return dict(result=s["message"], seed=s["seed"], condition=s["condition"])
            if "operate" in a.only:
                g = page("operate")
                r = Recorder(g, OUT / "demo_v3_operate.mp4")
                r.start()
                api("/api/control", cmd="start", source="sim", condition="combined", seed=a.seed, mode="full")
                g.wait_for_timeout(1500)
                res = finish(g)
                info["operate"] = dict(r.stop(), **res)
                g.close()
            if "disturbance" in a.only:
                g = page("operate")
                r = Recorder(g, OUT / "demo_v3_disturbance.mp4")
                r.start()
                api("/api/control", cmd="start", source="sim", condition="standard", seed=a.disturb_seed, mode="full")
                g.wait_for_timeout(1500)
                api("/api/control", cmd="disturb", kind="push_mid_grasp")
                res = finish(g)
                ev = g.evaluate("window.__visor.live.events.map(e => [e.t, e.kind, e.label])")
                info["disturbance"] = dict(r.stop(), **res, events=ev[:40])
                g.close()
            if "present" in a.only:
                g = page("present")
                g.wait_for_selector("section.beat", timeout=30000)
                g.wait_for_timeout(2500)
                r = Recorder(g, OUT / "demo_v3_present.mp4")
                r.start()
                for i in range(g.locator("section.beat").count()):
                    if i:
                        g.evaluate("(i) => document.querySelectorAll('section.beat')[i].scrollIntoView({block: 'center', behavior: 'smooth'})", i)
                    g.wait_for_timeout(6500 if i in (0, 5, 7) else 5000)
                info["present"] = r.stop()
                g.close()
            if "twin" in a.only:
                g = page("twin")
                r = Recorder(g, OUT / "demo_v3_twin.mp4")
                r.start()
                api("/api/control", cmd="start", source="sim", condition="combined", seed=a.seed + 10, mode="full")
                g.wait_for_timeout(6000)
                for k in ("k", "c", "f"):                    # candidate paths, contact points, contact forces
                    g.keyboard.press(k)
                    g.wait_for_timeout(1800)
                g.evaluate("window.__twin.setView('gripper', 1200)")
                g.wait_for_timeout(5000)
                g.evaluate("window.__twin.setView('free', 1000)")
                g.wait_for_timeout(1200)
                g.evaluate("window.__twin.focus('gripper')")
                for _ in range(8):
                    g.mouse.move(1000, 500)
                    g.mouse.wheel(0, -120)
                    g.wait_for_timeout(300)
                g.wait_for_timeout(3000)
                g.keyboard.press("g")                        # collision geometry
                g.wait_for_timeout(2500)
                g.keyboard.press("g")
                g.evaluate("window.__twin.setView('side', 1200)")
                res = finish(g, 40)
                info["twin"] = dict(r.stop(), **res)
                g.close()
            b.close()
    finally:
        pf = OUT / "demo_v3_summary.json"
        old = json.loads(pf.read_text()) if pf.exists() else {}
        pf.write_text(json.dumps(dict(old, **info), indent=1))
        import psutil
        ps = psutil.Process(app.pid)
        for c in ps.children(recursive=True) + [ps]:
            try:
                c.kill()
            except psutil.Error:
                pass


if __name__ == "__main__":
    main()
