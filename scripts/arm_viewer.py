"""MuJoCo's own window, mirroring what Mission Control shows (real arm, Mock rig or twin). It only looks.

    python scripts/arm_viewer.py --port 8765

White dots: the path of the action the world model has chosen; coloured dots: its best rivals; pale cubes: where it expects them."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw.arm_reader import camera_opposite  # noqa: E402
from visor.sim.scene import Scene  # noqa: E402
from visor.viz.imagination import add_viewer_geoms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--patience", type=float, default=5, help="seconds without Mission Control before the window closes")
    a = ap.parse_args()
    url, sc, lost = f"http://127.0.0.1:{a.port}/api/mirror", Scene(), None
    sc.set_camera_side(camera_opposite())
    m, d = sc.m, sc.d
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.elevation, v.cam.azimuth = [0, 0.05, 0.08], 0.95, -35, 90
        while v.is_running():
            t0 = time.time()
            try:
                r = json.loads(urllib.request.urlopen(url, timeout=1).read())
                lost = None
            except OSError:
                lost = lost or t0
                if t0 - lost > a.patience:                      # Mission Control is closed
                    break
                r = {}
            if "qpos" in r:
                x, y, w = r["base"]
                R = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])
                at = lambda p: R @ np.asarray(p, float) + [x, y, 0]
                with v.lock():
                    d.qpos[:] = r["qpos"]
                    m.body_pos[sc.base_bid][:2], m.body_quat[sc.base_bid] = [x, y], [np.cos(w / 2), 0, 0, np.sin(w / 2)]
                    m.body_pos[sc.bin_bids, :2] = r["bins"]
                    mujoco.mj_forward(m, d)
                    add_viewer_geoms(v.user_scn, [dict(chosen=f["id"] == r["chosen"], t=1 - 0.4 * i, path=[at(p) for p in f["path"]],
                                                       cubes=[at(p) for p in f["cubes"]]) for i, f in enumerate(r["futures"])])
                v.sync()
            time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))


if __name__ == "__main__":
    main()
