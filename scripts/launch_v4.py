"""V.I.S.O.R. v4 one-command launcher (runs from the saved checkpoints; nothing is trained).

  python scripts/launch_v4.py                Mission Control on a live random `combined` scene, MuJoCo's own viewer on
                                             another scene, and the v4 report in the browser
  python scripts/launch_v4.py --camera-mode overhead_only   start with one camera (default: overhead_wrist)
  python scripts/launch_v4.py --no-viewer    without the MuJoCo viewer
  python scripts/launch_v4.py --no-report    without opening the report
  python scripts/launch_v4.py --browser      Mission Control in the browser instead of its own window

Closing the Mission Control window (or Ctrl+C) stops every process that was started here. The arm is never driven:
real runs go through scripts/run_real.py, which asks for a typed confirmation and starts in shadow mode.
"""
from __future__ import annotations

import argparse
import json
import os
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


def post(url: str, body: dict) -> None:
    urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                                  headers={"Content-Type": "application/json"}), timeout=10)


def free_port(first: int) -> int:
    """``first``, or the next port nobody listens on (a second copy must not take over the first one's server)."""
    for p in range(first, first + 20):
        with socket.socket() as s:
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
    a = ap.parse_args()
    port = free_port(a.port)
    os.environ["VISOR_CONFIG"] = "config_v4.yaml"              # v5 changed config.yaml; v4 runs its own frozen config
    url = f"http://127.0.0.1:{port}"
    report = ROOT / "outputs" / "report_v4.html"
    # first, so that Mission Control opens in front of the browser
    if not a.no_report:
        webbrowser.open(report.as_uri()) if report.exists() else print("[launch] no report yet: python scripts/make_report_v4.py")
    app = subprocess.Popen([sys.executable, "-m", "visor.app", "--port", str(port), "--camera-mode", a.camera_mode] + (["--browser"] if a.browser else []), cwd=ROOT)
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
        seed = 700000 + int(time.time()) % 10000                 # a range no training, validation or test uses
        post(url + "/api/control", dict(cmd="start", source="sim", condition=a.condition, seed=seed, mode="full"))
        post(url + "/api/control", dict(cmd="autoplay", value=True))            # a new scene follows each finished one
        print(f"[launch] Mission Control at {url}, live {a.condition} scene, seed {seed}, {a.camera_mode}")
        if not a.no_viewer:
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
