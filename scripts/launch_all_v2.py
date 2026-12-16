"""V.I.S.O.R. v2 one-command launcher (runs from existing checkpoints; nothing is retrained).

  python scripts/launch_all_v2.py               Mission Control (live random `combined` sim episode), the live MuJoCo
                                                viewer with the imagination overlay, and the v2 report in the browser
  python scripts/launch_all_v2.py --report-only just (re)build and open outputs/report_v2.html
  python scripts/launch_all_v2.py --no-viewer   skip the MuJoCo viewer
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--browser", action="store_true", help="Mission Control in the browser instead of a window")
    a = ap.parse_args()
    subprocess.run([PY, "scripts/make_report_v2.py"], cwd=ROOT, check=True)
    webbrowser.open((ROOT / "outputs" / "report_v2.html").as_uri())
    if a.report_only:
        return
    app = subprocess.Popen([PY, "-m", "visor.app"] + (["--browser"] if a.browser else []), cwd=ROOT)
    for _ in range(150):                               # wait for the server, then start a live combined episode
        try:
            urllib.request.urlopen("http://127.0.0.1:8765/api/status", timeout=0.5)
            break
        except Exception:
            time.sleep(0.2)
    seed = 990000 + int(time.time()) % 10000
    body = json.dumps(dict(cmd="start", source="sim", condition="combined", seed=seed, mode="full")).encode()
    try:
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/api/control", data=body, method="POST",
                                                      headers={"Content-Type": "application/json"}), timeout=5)
        print(f"[launch] Mission Control: live combined episode, seed {seed}")
    except Exception as e:
        print("[launch] could not start the episode automatically:", e)
    viewer = None
    if not a.no_viewer:
        cmd = ["mjpython" if sys.platform == "darwin" else PY, "scripts/run_demo.py", "--viewer", "--condition", "random"]
        viewer = subprocess.Popen(cmd, cwd=ROOT)
    try:
        app.wait()
    finally:
        if viewer is not None:
            viewer.terminate()


if __name__ == "__main__":
    main()
