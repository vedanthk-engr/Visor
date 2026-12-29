"""V.I.S.O.R. v5 one-command launcher (runs from the saved checkpoints; nothing is trained).

  python scripts/launch_v5.py                Mission Control (Operate) on a live random `combined` scene, MuJoCo's own
                                             viewer on another scene, the v5 report and the judge pack in the browser
  python scripts/launch_v5.py --theatre      also the Imagination Theatre, full screen on the second display
  python scripts/launch_v5.py --judge        open Judge Mode instead (trials, placement guide, scoreboard); no live scene
  python scripts/launch_v5.py --arm          follow the real arm (watch only) if it answers, else the simulation
  python scripts/launch_v5.py --real         work the real arm from the window: place, Start, Stop (scripts/mission_control.py)
  python scripts/launch_v5.py --camera-mode overhead_only   start with one camera (default: overhead_wrist)
  python scripts/launch_v5.py --no-viewer --no-report --browser    leave parts out / use the browser

Closing the Mission Control window (or Ctrl+C) stops every process that was started here. Without --real
the arm is never driven.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(url: str, timeout: float = 1.0) -> dict:
    return json.loads(urllib.request.urlopen(url, timeout=timeout).read())


def post(url: str, body: dict) -> dict:
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                                  headers={"Content-Type": "application/json"}), timeout=10).read())


def free_port(first: int) -> int:
    """``first``, or the next port nobody listens on (a second copy must not take over the first one's server)."""
    for p in range(first, first + 20):
        with socket.socket() as s:
            s.settimeout(0.25)                          # Windows takes 2 s to say that nobody listens
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise SystemExit(f"no free port near {first}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--condition", default="combined")
    ap.add_argument("--camera-mode", dest="camera_mode", choices=["overhead_wrist", "overhead_only"], default="overhead_wrist")
    ap.add_argument("--theatre", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--arm", action="store_true")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    if a.real:
        raise SystemExit(subprocess.call([sys.executable, "scripts/mission_control.py", "--engine", "real", "--port", str(a.port)] + ["--no-viewer"] * a.no_viewer
                                         + ["--browser"] * a.browser, cwd=ROOT))
    if a.arm:                                                    # two copies would fight for the arm's serial port
        try:
            get(f"http://127.0.0.1:{a.port}/api/status")
            raise SystemExit("[launch] Mission Control is already running. Use its window, or close it first.")
        except OSError:
            pass
    port = free_port(a.port)
    url = f"http://127.0.0.1:{port}"
    # first, so that Mission Control opens in front of the browser
    if not a.no_report:
        for f in (ROOT / "judge_pack" / "INDEX.html", ROOT / "outputs" / "report_v5.html"):
            webbrowser.open(f.as_uri()) if f.exists() else print(f"[launch] {f.name} is missing: python scripts/make_report_v5.py")
    app = subprocess.Popen([sys.executable, "-m", "visor.app", "--port", str(port), "--camera-mode", a.camera_mode, "--page", "judge" if a.judge else "operate"]
                           + ["--browser"] * a.browser + ["--theatre"] * a.theatre, cwd=ROOT)
    viewer = None
    try:
        for _ in range(240):                                     # processes and kernels need ~10-20 s on a cold start
            if app.poll() is not None:
                raise SystemExit("[launch] Mission Control stopped while starting, see the messages above")
            try:
                if get(url + "/api/status").get("state", "booting") != "booting":
                    break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            raise SystemExit("[launch] Mission Control did not become ready within 60 s")
        if a.judge:
            print(f"[launch] Judge Mode at {url}/#judge, {a.camera_mode}")
        else:
            seed = 700000 + int(time.time()) % 10000             # a range no training, validation or test uses
            arm = post(url + "/api/control", dict(cmd="start", source="arm", condition="standard", seed=seed, mode="full")) if a.arm else {}
            if arm.get("ok"):
                print("[launch] following the real arm (watch only)")
            else:
                if a.arm:
                    print(f"[launch] real arm: {arm.get('error')} Showing the simulation. Fix it, choose Real arm (watch), press Restart.")
                post(url + "/api/control", dict(cmd="start", source="sim", condition=a.condition, seed=seed, mode="full"))
                post(url + "/api/control", dict(cmd="autoplay", value=True))    # a new scene follows each finished one
            print(f"[launch] Mission Control at {url}, live {a.condition} scene, seed {seed}, {a.camera_mode}")
        if not a.no_viewer and not a.judge:
            py = "mjpython" if sys.platform == "darwin" else sys.executable
            viewer = subprocess.Popen([py, "scripts/run_demo.py", "--viewer", "--condition", "random", "--camera-mode", a.camera_mode], cwd=ROOT)
        app.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in (viewer, app):
            if p is not None and p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
