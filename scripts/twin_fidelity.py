"""Compare the browser twin with MuJoCo's renderer: same paused state, same model cameras, side by side.

    python scripts/twin_fidelity.py --port 8770 --condition combined --seed 990005 --out docs/images/v3/twin_vs_mujoco.png
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--condition", default="combined")
    ap.add_argument("--seed", type=int, default=990005)
    ap.add_argument("--wait", type=float, default=12)
    ap.add_argument("--out", default="docs/images/v3/twin_vs_mujoco.png")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    def ctl(**b):
        r = urllib.request.Request(base + "/api/control", json.dumps(b).encode(), {"content-type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=5))

    def frame(cam):
        s = urllib.request.urlopen(f"{base}/mjpeg/{cam}", timeout=5)
        buf = b""
        while buf.count(b"\xff\xd9") < 1:
            buf += s.read(4096)
        return Image.open(io.BytesIO(buf[buf.index(b"\xff\xd8"):buf.index(b"\xff\xd9") + 2])).convert("RGB")

    print(ctl(cmd="start", source="sim", condition=a.condition, seed=a.seed, mode="full"))
    time.sleep(a.wait)
    ctl(cmd="pause")
    time.sleep(1.5)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--use-angle=d3d11", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport=dict(width=1600, height=900))
        pg.goto(base + "/#/operate")
        pg.wait_for_function("window.__twin && window.__twin.ready", timeout=30000)
        for k in ("ghosts", "paths", "candidates", "errors", "badges"):
            pg.evaluate("(k) => window.__visor.ui.getState().flag(k, false)", k)
        time.sleep(2)
        rows, stats = [], {}
        for cam, model_cam, w, h in (("overhead", "overhead", 960, 720), ("wrist", "wrist_cam", 480, 360)):
            mj = frame(cam)
            u = pg.evaluate("([c, w, h]) => window.__twin.snapshot(c, w, h)", [model_cam, w, h])
            tw = Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGB")
            A, B = np.asarray(mj, float), np.asarray(tw.resize(mj.size), float)
            d = np.abs(A - B).mean(2)
            stats[cam] = dict(mean_abs_diff=round(float(d.mean()), 2), p95=round(float(np.percentile(d, 95)), 1),
                              mean_mujoco=[round(x, 1) for x in A.mean((0, 1))], mean_twin=[round(x, 1) for x in B.mean((0, 1))],
                              centre_mujoco=A[int(h * .75), w // 2].tolist(), centre_twin=B[int(h * .75), w // 2].tolist())
            rows.append((mj.resize((960, 720)), tw.resize((960, 720))))
        b.close()
    W = Image.new("RGB", (1930, 2 * 760), (10, 12, 16))
    g = ImageDraw.Draw(W)
    for i, (m, t) in enumerate(rows):
        for j, (im, n) in enumerate(((m, "MuJoCo renderer"), (t, "Mission Control twin (three.js)"))):
            W.paste(im, (j * 970, i * 760 + 34))
            g.text((j * 970 + 8, i * 760 + 8), f"{n}, {('overhead', 'wrist')[i]} camera", fill=(230, 234, 240), font_size=18)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    W.save(a.out)
    ctl(cmd="stop")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
