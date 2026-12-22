"""Label real wrist pictures (about 100 are enough) so that the wrist network can be trained on them as well.

    python scripts/label_real.py --capture 100                  # save pictures while YOU move the arm by hand (torque off)
    python scripts/label_real.py                                # label them: click and keys, suggestions are pre-drawn
    python scripts/label_real.py --check                        # how good are the current models on the labelled pictures
    python scripts/label_real.py --rehearse                     # the whole path on simulated pictures, no window

Window: 1 / 2 / 3 select the red / green / blue cube, click its centre, right click = not visible.  h = the selected cube is
held, n = nothing is held.  If it is held: i = it would land inside the bin, r = on the rim, o = outside.
Enter = save and next, b = back, q = stop.  Labels are small JSON files next to the pictures (data/real_labels/wrist/).
Afterwards: python scripts/train_wrist.py real, then train (each real picture counts 20 times).
Nothing in this script moves the arm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
DIR = Path("data/real_labels/wrist")
COL = [(60, 60, 235), (70, 190, 70), (235, 130, 50)]         # BGR
LAND = ["inside", "rim", "outside"]


def suggest(net, rgb) -> dict:
    """First guess of the label from the current network (the person only corrects it)."""
    n = net(rgb) if net else None
    if n is None:
        return dict(uv=[None] * 3, held=-1, landing=None)
    h = int(np.argmax(n["held"])) - 1
    return dict(uv=[[float(v) for v in n["uv"][i]] if n["visible"][i] > 0.5 else None for i in range(3)], held=h,
                landing=LAND[int(np.argmax(n["landing"][1:]))] if h >= 0 else None)


def load_net():
    from visor.perception.wrist_net import WristNetRunner
    p = Path("checkpoints/v4/overhead_wrist/wrist.onnx")
    return WristNetRunner(p) if p.exists() else None


def capture(n: int, every: float) -> None:
    import yaml

    from visor.cameras import load_specs
    from visor.hw.camera import USBCamera
    from visor.paths import load_config
    cfg = load_config()
    c = yaml.safe_load(Path(cfg["hw"]["cameras"]).read_text(encoding="utf-8"))["wrist"]
    s = load_specs(cfg)["wrist"]
    cam = USBCamera(c["index"], s.capture[0], s.capture[1], s.fps)
    cam.connect()
    DIR.mkdir(parents=True, exist_ok=True)
    k0 = len(list(DIR.glob("*.png")))
    print("Move the arm by hand over cubes and bins, with and without a cube between the fingers. Ctrl+C stops.")
    for k in range(n):
        time.sleep(every)
        rgb = cv2.resize(cam.read().rgb, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(DIR / f"w{k0 + k:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"\r{k + 1}/{n}", end="", flush=True)
    cam.disconnect()


def draw(img, lab, sel) -> np.ndarray:
    v = cv2.resize(img, (960, 720), interpolation=cv2.INTER_LINEAR)
    for i, uv in enumerate(lab["uv"]):
        if uv:
            p = (int(uv[0] * 3), int(uv[1] * 3))
            cv2.circle(v, p, 12, COL[i], 3 if i == sel else 1)
            cv2.drawMarker(v, p, COL[i], cv2.MARKER_CROSS, 14, 1)
    held = "nothing held" if lab["held"] < 0 else f"holds {['red', 'green', 'blue'][lab['held']]}, lands {lab['landing'] or '?'}"
    cv2.rectangle(v, (0, 0), (960, 30), (25, 25, 25), -1)
    cv2.putText(v, f"selected: {['red', 'green', 'blue'][sel]}   {held}", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return v


def label() -> None:
    files = sorted(DIR.glob("*.png"))
    todo = [k for k, f in enumerate(files) if not f.with_suffix(".json").exists()]
    if not files or not todo:
        print(f"{len(files)} pictures, all labelled." if files else f"No pictures in {DIR}; first run --capture.")
        return
    net, st = load_net(), dict(sel=0, lab=None)

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["lab"]["uv"][st["sel"]] = [x / 3, y / 3]
        elif ev == cv2.EVENT_RBUTTONDOWN:
            st["lab"]["uv"][st["sel"]] = None
    cv2.namedWindow("label")
    cv2.setMouseCallback("label", mouse)
    k = todo[0]
    while k < len(files):
        img = cv2.imread(str(files[k]))
        j = files[k].with_suffix(".json")
        st["lab"] = json.loads(j.read_text()) if j.exists() else suggest(net, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        while True:
            cv2.imshow("label", draw(img, st["lab"], st["sel"]))
            c = cv2.waitKey(30) & 0xFF
            if c in (49, 50, 51):
                st["sel"] = c - 49
            elif c == ord("h"):
                st["lab"]["held"] = st["sel"]
            elif c == ord("n"):
                st["lab"].update(held=-1, landing=None)
            elif c in map(ord, "iro"):
                st["lab"]["landing"] = {"i": "inside", "r": "rim", "o": "outside"}[chr(c)]
            elif c == 13 and (st["lab"]["held"] < 0 or st["lab"]["landing"]):
                j.write_text(json.dumps(st["lab"]))
                k += 1
                break
            elif c == ord("b") and k:
                k -= 1
                break
            elif c in (ord("q"), 27):
                return
    print("All pictures are labelled.")


def arrays(folder: Path = DIR) -> dict | None:
    """Labelled pictures in the format of scripts/train_wrist.py; None without labels."""
    F = [f for f in sorted(Path(folder).glob("*.png")) if f.with_suffix(".json").exists()]
    if not F:
        return None
    L = [json.loads(f.with_suffix(".json").read_text()) for f in F]
    x = np.stack([cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), (160, 120), interpolation=cv2.INTER_AREA) for f in F])
    return dict(x=x, uv=np.array([[u or [0, 0] for u in l["uv"]] for l in L], np.float32), vis=np.array([[u is not None for u in l["uv"]] for l in L]),
                held=np.array([l["held"] + 1 for l in L]), land=np.array([0 if l["held"] < 0 else 1 + LAND.index(l["landing"]) for l in L]))


def check(folder: Path = DIR) -> dict:
    D, net = arrays(folder), load_net()
    if D is None or net is None:
        print("No labelled pictures or no network.")
        return {}
    R = [net(x) for x in D["x"]]
    e = [np.linalg.norm(r["uv"][i] - D["uv"][k][i]) for k, r in enumerate(R) for i in range(3) if D["vis"][k][i]]
    h = D["held"] > 0
    out = dict(pictures=len(R), centre_error_px=round(float(np.median(e)), 2), held_accuracy=round(float(np.mean([np.argmax(r["held"]) == t for r, t in zip(R, D["held"])])), 4),
               landing_accuracy=round(float(np.mean([1 + np.argmax(r["landing"][1:]) == t for r, t in zip(R, D["land"]) if t])), 4) if h.any() else None)
    print(out)
    return out


def rehearse(n: int = 24) -> None:
    """Save simulated pictures with true labels, read them back and run the check: proves files and training format."""
    from eval_wrist import views
    from train_wrist import label as truth
    from visor.sim.scene import Scene
    import mujoco
    out = Path("data/mock_real/labels/wrist")
    out.mkdir(parents=True, exist_ok=True)
    sc = Scene()
    sc.cube_gids = [sc.m.body_geomadr[sc.m.jnt_bodyid[np.flatnonzero(sc.m.jnt_qposadr == q)[0]]] for q in sc.cube_qadr]
    ren = mujoco.Renderer(sc.m, 120, 160)
    ren.enable_segmentation_rendering()
    k = 0
    for s in range(99):
        for _, _, _, rgb, tr in views(sc, 965900 + s, "combined", np.random.default_rng(s), 1.0):
            ren.update_scene(sc.d, camera="wrist_cam")
            uv, vis, h, l = truth(sc, tr, ren.render()[..., 0])
            cv2.imwrite(str(out / f"w{k:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            (out / f"w{k:04d}.json").write_text(json.dumps(dict(uv=[[float(a) for a in u] if v else None for u, v in zip(uv, vis)], held=h - 1, landing=LAND[l - 1] if l else None)))
            k += 1
            if k == n:
                check(out)
                return


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=int, default=0, metavar="N")
    ap.add_argument("--every", type=float, default=0.7, help="seconds between captured pictures")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rehearse", action="store_true")
    a = ap.parse_args()
    capture(a.capture, a.every) if a.capture else check() if a.check else rehearse() if a.rehearse else label()
