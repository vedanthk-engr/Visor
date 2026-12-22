"""Demo videos of Mission Control v4: the real app in a browser, 1920x1080, 30 frames per second, real time.

    python scripts/make_videos_v4.py [--only wrist overhead fallback two_eyes]

  outputs/demo_v4_operate_wrist.mp4     a whole `combined` scene in Operate, both cameras
  outputs/demo_v4_operate_overhead.mp4  the same scene with the overhead camera only
  outputs/demo_v4_fallback.mp4          the wrist camera is unplugged during a run; VISOR goes on with one camera
  outputs/demo_v4_two_eyes.mp4          Present, "Two eyes vs one": one scene recorded in both modes, around the release check
Scenes come from the validation and demo ranges, never from the test range. Nothing is cut, sped up or staged (the two-eyes
chapter itself plays the moment of the check in slow motion, and says so).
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
    ap.add_argument("--only", nargs="*", default=["wrist", "overhead", "fallback", "two_eyes"])
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--seed", type=int, default=990005)
    ap.add_argument("--pair_seed", type=int, default=965000)
    ap.add_argument("--pair_disturb", default="rim")
    ap.add_argument("--caption", default=None)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    def api(path, **body):
        q = urllib.request.Request(base + path, data=json.dumps(body).encode() if body else None, headers={"content-type": "application/json"})
        return json.loads(urllib.request.urlopen(q, timeout=10).read())
    app = subprocess.Popen([sys.executable, "-m", "visor.app", "--headless", "--port", str(a.port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = {}

    def until(f, limit=90):
        t = time.time()
        while time.time() - t < limit:
            try:
                if f(api("/api/status")):
                    return True
            except OSError:
                pass
            time.sleep(0.25)
        return False

    def mode(m):
        until(lambda s: s["state"] not in ("booting", "running", "starting"))
        api("/api/control", cmd="camera_mode", value=m)
        until(lambda s: s.get("camera_mode") == m and s["state"] != "booting")
        time.sleep(3)
    try:
        until(lambda s: s["state"] != "booting")
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])

            def page(ws):
                g = b.new_page(viewport=dict(width=1920, height=1080))
                g.add_init_script("localStorage.setItem('visor-ui-4', JSON.stringify({state: {welcome: false}, version: 0}))")
                g.goto(f"{base}/#{ws}")
                g.wait_for_function("window.__visor && window.__visor.live", timeout=30000)
                g.wait_for_timeout(5000)
                return g

            def finish(g, limit=110):
                t = time.time()
                while time.time() - t < limit and api("/api/status")["state"] not in ("done", "error", "estop"):
                    g.wait_for_timeout(250)
                g.wait_for_timeout(2500)
                s = api("/api/status")
                return dict(result=s["message"], seed=s["seed"], condition=s["condition"], camera_mode=s.get("camera_mode"), fallback=s.get("fallback"), run_id=s["run_id"])
            for k, m in (("wrist", "overhead_wrist"), ("overhead", "overhead_only")):
                if k in a.only:
                    mode(m)
                    g = page("operate")
                    r = Recorder(g, OUT / f"demo_v4_operate_{k}.mp4")
                    r.start()
                    api("/api/control", cmd="start", source="sim", condition="combined", seed=a.seed, mode="full")
                    g.wait_for_timeout(1500)
                    res = finish(g)
                    info[k] = dict(r.stop(), **res)
                    g.close()
            if "fallback" in a.only:
                mode("overhead_wrist")
                g = page("operate")
                r = Recorder(g, OUT / "demo_v4_fallback.mp4")
                r.start()
                api("/api/control", cmd="start", source="sim", condition="combined", seed=a.seed + 1, mode="full")
                g.wait_for_timeout(8500)
                api("/api/control", cmd="wrist_fault", kind="drop")
                res = finish(g)
                info["fallback"] = dict(r.stop(), **res)
                g.close()
            if "two_eyes" in a.only:
                runs = {}
                for m in ("overhead_wrist", "overhead_only"):
                    mode(m)
                    api("/api/control", cmd="start", source="sim", condition="standard", seed=a.pair_seed, mode="full", disturb=a.pair_disturb)
                    time.sleep(2)
                    until(lambda s: s["state"] in ("done", "error", "estop"), 120)
                    s = api("/api/status")
                    runs[m] = s["run_id"]
                    print(m, s["run_id"], s["message"], flush=True)
                    time.sleep(2)
                spec = dict(wrist=runs["overhead_wrist"], overhead=runs["overhead_only"], seed=a.pair_seed, disturb=a.pair_disturb)
                if a.caption:
                    spec["caption"] = a.caption
                (ROOT / "results/v4/two_eyes.json").write_text(json.dumps(spec, indent=1))
                g = page("present")
                g.locator("[data-beat=two-eyes]").wait_for(timeout=60000)
                g.evaluate("document.querySelector('[data-beat=two-eyes]').scrollIntoView({block: 'center'})")
                g.get_by_test_id("duo").wait_for(timeout=30000)
                g.wait_for_timeout(3000)
                r = Recorder(g, OUT / "demo_v4_two_eyes.mp4")
                r.start()
                g.wait_for_timeout(32000)
                info["two_eyes"] = dict(r.stop(), **spec)
                g.close()
            b.close()
    finally:
        pf = OUT / "demo_v4_summary.json"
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
