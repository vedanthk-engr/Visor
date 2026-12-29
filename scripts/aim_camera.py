"""Live window for aiming the overhead camera, and the new camera position afterwards (no board needed).

    python scripts/aim_camera.py             # aim: leave the bins and cubes lying, tilt the CAMERA HEAD until they fill the yellow outlines
    python scripts/aim_camera.py --solve     # camera fixed: table position from the wood grain -> calib/table.yaml (backup kept)

Reads the camera only; the arm never moves. The table map is carried over from the reference picture taken when aiming
starts, so nothing else may change in between: not the arm base, and not the bins and cubes.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw import calibrate as C  # noqa: E402
from visor.hw.factory import open_usb_camera  # noqa: E402
from visor.hw.wood import register, save_reference  # noqa: E402
from visor.paths import load_config  # noqa: E402

AIM = np.array([0.0, 0.072])                                # table point for the picture centre: middle of all layouts
NAMES = ("red", "green", "blue")


def tilted(cam: dict) -> dict:
    """The camera turned on the spot (shortest way) until its middle ray meets ``AIM``."""
    p = np.asarray(cam["pos"], float)
    a = np.asarray(cam["R"], float) @ np.array([0.0, 0.0, -1.0])
    b = np.r_[AIM, 0.0] - p
    b /= np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    R = cv2.Rodrigues(v / max(s, 1e-9) * np.arctan2(s, a @ b))[0]
    print(f"camera head has to tilt {np.degrees(np.arctan2(s, a @ b)):.0f} degrees towards the arm")
    return dict(cam, R=R @ np.asarray(cam["R"], float))


def targets(cam: dict, rgb: np.ndarray, slide: bool = False) -> list:
    """Outlines (picture points) that the objects lying there now will have once the camera is aimed."""
    from visor.perception.rgb_estimator import RGBEstimator
    e = RGBEstimator(cam)
    b = e.detect_bins(rgb)
    bins = e.bin_xy_new
    e.bins_world = b if b is not None else np.where(np.isfinite(bins), bins, 3.0)
    p, yaw, seen = e.detect_cubes(rgb)
    now = e.ray_plane(np.array([[cam["w"] / 2, cam["h"] / 2]]), 0.0)[0, :2]
    if slide:
        t = RGBEstimator(dict(cam, pos=np.asarray(cam["pos"], float) + np.r_[AIM - now, 0]))
    else:                                                  # fixed mount: turn the camera head on the spot
        t = RGBEstimator(tilted(cam))
    out = []
    for xy, w, ok, h, z in [(bins[i], e.bin_yaw[i], np.isfinite(bins[i]).all(), e.bin_half, 0.03) for i in range(3)] + \
                           [(p[i, :2], yaw[i], seen[i], 0.0125, 0.025) for i in range(3)]:
        if ok:
            c, s = np.cos(w), np.sin(w)
            out.append(t.project(np.array([[xy[0] + c * a - s * b, xy[1] + s * a + c * b, z]
                                           for a, b in ((h, h), (h, -h), (-h, -h), (-h, h))])))
    if slide:
        print(f"camera has to move {1000 * (AIM - now)[1]:+.0f} mm towards the arm, {1000 * (now - AIM)[0]:+.0f} mm to the right "
              "(seen from behind the arm)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--slide", action="store_true", help="the mount itself can be moved (default: only the camera head is tilted)")
    ap.add_argument("--restart", action="store_true", help="take a new reference picture (only if the camera still stands where table.yaml says)")
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    out = Path(cfg["hw"].get("calib_dir", "calib"))
    ref_png, ref_yaml = out / "aim_reference.png", out / "aim_reference.yaml"
    camera = open_usb_camera(cfg, "overhead")
    camera.connect()
    try:
        if a.solve:
            if not ref_png.exists():
                sys.exit("run scripts/aim_camera.py first")
            time.sleep(1.0)
            new = C.grab(camera, 3)
            K = yaml.safe_load((out / "camera.yaml").read_text(encoding="utf-8"))
            old = cv2.imread(str(ref_png))[..., ::-1].copy()
            r = register(old, yaml.safe_load(ref_yaml.read_text(encoding="utf-8")), new, K)
            print({k: v for k, v in r.items() if k not in ("R", "pos")})
            if not r["ok"]:
                sys.exit("FAIL: " + r["error"])
            back = out / "backup" / f"table_{time.strftime('%Y%m%d_%H%M%S')}.yaml"
            back.parent.mkdir(exist_ok=True)
            shutil.copy2(out / "table.yaml", back)
            r["plane"] = dict(normal=[0, 0, 1], d=0.0)
            (out / "table.yaml").write_text(yaml.safe_dump({k: r[k] for k in ("R", "pos", "plane", "residuals", "method", "time")}),
                                            encoding="utf-8")
            save_reference(out, new)
            print(f"PASS: camera position saved (old one in {back})")
            return
        time.sleep(1.0)
        cam = C.load_camera(out)
        # the picture must belong to the present table.yaml: started again halfway, the first picture stays the reference
        again = not a.restart and ref_png.exists() and ref_yaml.exists() and ref_yaml.read_bytes() == (out / "table.yaml").read_bytes()
        rgb = cv2.imread(str(ref_png))[..., ::-1].copy() if again else C.grab(camera, 3)
        T = targets(cam, rgb, a.slide)
        if len(T) < 3:
            sys.exit("too few cubes / bins seen: put all of them on the table first")
        if not again:
            cv2.imwrite(str(ref_png), rgb[..., ::-1])
            shutil.copy2(out / "table.yaml", ref_yaml)
        print(("Move" if a.slide else "Tilt") + " the CAMERA (not the bins) until the real bins and cubes lie in the yellow outlines (1-2 cm is close enough).\n"
              "Fix it firmly, then click the window and press ENTER.")
        while True:
            im = camera.read().rgb[..., ::-1].copy()
            for q in T:
                cv2.polylines(im, [np.round(q).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(im, ("move" if a.slide else "tilt") + " the CAMERA until bins and cubes fill the yellow outlines, fix it, then ENTER", (14, 526), 0, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("VISOR: aim the overhead camera", im)
            if cv2.waitKey(30) in (13, 27):
                break
        cv2.destroyAllWindows()
        print("Now leave everything lying and run: python scripts/aim_camera.py --solve")
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
