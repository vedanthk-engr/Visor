"""Live window that shows where every cube and bin goes for a practice layout (the same one run_real.py asks for).

    python scripts/place_objects.py --seed 940000

Outline in the object's colour = its place; it turns white with "ok" when the object lies there. Reads the camera only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.finale.guide import compare  # noqa: E402
from visor.finale.scenegen import outlines  # noqa: E402
from visor.hw import calibrate as C  # noqa: E402
from visor.hw.camera_guard import sample_real  # noqa: E402
from visor.hw.factory import open_usb_camera  # noqa: E402
from visor.paths import load_config  # noqa: E402

BGR = [(60, 60, 255), (80, 220, 60), (255, 150, 50)]


def draw(rgb: np.ndarray, est, target: dict, found: dict) -> tuple[np.ndarray, dict]:
    m = dict(cube_xy=[found[f"{c} cube"] or (np.nan, np.nan) for c in ("red", "green", "blue")], cube_yaw=target["cube_yaw"],
             bin_xy=[found[f"{c} bin"] or (np.nan, np.nan) for c in ("red", "green", "blue")])
    st = compare(target, m)
    img = rgb[..., ::-1].copy()
    from visor.sim.randomize import SceneConfig
    ol = outlines(SceneConfig.from_dict(target))
    for o, q in zip(st["objects"], ol["cubes"] + ol["bins"]):
        p = np.round(est.project(q)).astype(np.int32)
        cv2.polylines(img, [p], True, (255, 255, 255) if o["ok"] else BGR[o["i"]], 2 if o["ok"] else 3, cv2.LINE_AA)
        cv2.putText(img, f"{o['name']}{': ok' if o['ok'] else ''}", (int(p[:, 0].min()), int(p[:, 1].min()) - 7), 0, 0.55,
                    (255, 255, 255) if o["ok"] else BGR[o["i"]], 2, cv2.LINE_AA)
    cv2.putText(img, f"{st['n_ok']} of {st['n']} in place   (ENTER = finished)", (14, 24), 0, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return img, st


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=940000)
    a = ap.parse_args()
    cfg = load_config("config.yaml")
    d = Path(cfg["hw"].get("calib_dir", "calib"))
    cam, base = C.load_camera(d), json.loads((d / "base_pose.json").read_text(encoding="utf-8"))["base"]
    target = sample_real(a.seed, "standard").to_dict()
    from visor.hw.wood import follow
    from visor.perception.rgb_estimator import RGBEstimator
    camera = open_usb_camera(cfg, "overhead")
    camera.connect()
    time.sleep(1.0)
    cam, mm, why = follow(d, cam, C.grab(camera, 3))
    if cam is None:
        camera.disconnect()
        sys.exit(f"overhead camera: {why}. Aim it again: python scripts/aim_camera.py")
    print(f"camera moved {mm:.1f} mm since calibration, corrected" if not why else f"camera position not checked: {why}")
    est = RGBEstimator(cam, base)
    try:
        while True:
            found, _ = C.see_objects(camera, cam, base)
            img, st = draw(camera.read().rgb, est, target, found)
            cv2.imshow("VISOR: put the objects on their outlines", img)
            if cv2.waitKey(30) in (13, 27):
                break
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()
    for o in st["objects"]:
        print(f"  {o['name']:11s} {o['hint']}")
    print("ALL IN PLACE" if st["placed"] else f"{st['n_ok']} of {st['n']} in place")


if __name__ == "__main__":
    main()
