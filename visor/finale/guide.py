"""On-screen placement guide: target outlines over the live overhead picture, green when an object is in tolerance.

The operator places cubes and bins for a trial (on the printed sheet or freehand). With the arm parked, the robot's own
perception (the same estimator the planner uses) measures every object; each is compared with the trial's target:

* cube: centre within ``CUBE_MM`` and yaw within ``CUBE_DEG`` (90 deg symmetric);
* bin: centre within ``BIN_MM``;
* an object that is not found, or a cube found nearer another colour's target, is never "in place".

``measure`` -> ``compare`` -> ``overlay`` is what Judge Mode shows; ``placed`` is the gate before a trial starts. The
thresholds are placement tolerances, much looser than the perception error (~1-5 mm), and the guide refuses to call a
scene placed while any object is missing or out of tolerance.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from visor.finale.scenegen import BIN_OUTER, CUBE, outlines

CUBE_MM = 12.0
CUBE_DEG = 15.0
BIN_MM = 15.0
NAMES = ["red", "green", "blue"]
BGR = [(40, 40, 230), (60, 170, 40), (230, 90, 40)]


def measure(backend, est=None, frames: int = 2, base=None) -> dict:
    """Cube centres/yaws and bin centres (world) from the overhead camera with the arm parked.

    ``frames`` pictures are measured and the per-object median kept (webcam noise)."""
    from visor.planning.mpc import make_estimator
    cubes, yaws, bins = [], [], []
    for _ in range(max(1, frames)):
        e = est or make_estimator(backend)
        if base is not None and hasattr(e, "set_base_pose"):
            e.set_base_pose(list(base))                  # arm silhouette where the (calibrated) base really is
        rgb, depth = backend.observe_camera()
        if hasattr(e, "update_arm"):
            e.update_arm(backend.joints())
        b = e.detect_bins(rgb, depth)
        e.bins_world = b if b is not None else getattr(e, "bin_xy_new", None)
        cw, cy, vis = e.detect_cubes(rgb, depth)
        cw = np.where(vis[:, None], cw, np.nan)
        cubes.append(cw[:, :2])
        yaws.append(np.where(vis, cy, np.nan))
        bn = getattr(e, "bin_xy_new", None)
        bins.append(np.asarray(bn if bn is not None else np.full((3, 2), np.nan), float))
        est = None
    med = lambda a: np.nanmedian(np.array(a), axis=0) if np.isfinite(np.array(a)).any() else np.array(a)[0]  # noqa: E731
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return dict(cube_xy=med(cubes), cube_yaw=med(yaws), bin_xy=med(bins), rgb=rgb)


def _yaw_err(a: float, b: float) -> float:
    d = (a - b + math.pi / 4) % (math.pi / 2) - math.pi / 4
    return abs(math.degrees(d))


def compare(target: dict, m: dict) -> dict:
    """Per-object placement status of measurement ``m`` against target scene config ``target`` (dict)."""
    objs = []
    for i in range(3):
        p, t = np.asarray(m["cube_xy"][i], float), np.asarray(target["cube_xy"][i], float)
        if not np.isfinite(p).all():
            objs.append(dict(kind="cube", i=i, name=f"{NAMES[i]} cube", found=False, ok=False, err_mm=None,
                             yaw_err_deg=None, hint="not seen: is it on the table, in view, not under the arm?"))
            continue
        err = 1000 * float(np.linalg.norm(p - t))
        ye = _yaw_err(float(m["cube_yaw"][i]), float(target["cube_yaw"][i])) if np.isfinite(m["cube_yaw"][i]) else 0.0
        others = [1000 * float(np.linalg.norm(p - np.asarray(target["cube_xy"][k]))) for k in range(3) if k != i]
        swapped = min(others) < CUBE_MM and err > CUBE_MM
        ok = err <= CUBE_MM and ye <= CUBE_DEG
        d = 1000 * (t - p)
        hint = ("swapped with another colour" if swapped else
                "ok" if ok else (f"move {d[0]:+.0f} mm x, {d[1]:+.0f} mm y" if err > CUBE_MM else f"turn {ye:.0f} deg"))
        objs.append(dict(kind="cube", i=i, name=f"{NAMES[i]} cube", found=True, ok=bool(ok), err_mm=round(err, 1),
                         yaw_err_deg=round(ye, 1), dx_mm=round(float(d[0]), 1), dy_mm=round(float(d[1]), 1),
                         swapped=bool(swapped), hint=hint))
    for j in range(3):
        p, t = np.asarray(m["bin_xy"][j], float), np.asarray(target["bin_xy"][j], float)
        if not np.isfinite(p).all():
            objs.append(dict(kind="bin", i=j, name=f"{NAMES[j]} bin", found=False, ok=False, err_mm=None,
                             hint="not seen: whole bin in view, nothing on its rim?"))
            continue
        err = 1000 * float(np.linalg.norm(p - t))
        d = 1000 * (t - p)
        ok = err <= BIN_MM
        objs.append(dict(kind="bin", i=j, name=f"{NAMES[j]} bin", found=True, ok=bool(ok), err_mm=round(err, 1),
                         dx_mm=round(float(d[0]), 1), dy_mm=round(float(d[1]), 1),
                         hint="ok" if ok else f"move {d[0]:+.0f} mm x, {d[1]:+.0f} mm y"))
    n_ok = sum(o["ok"] for o in objs)
    return dict(objects=objs, n_ok=n_ok, n=len(objs), placed=n_ok == len(objs),
                tolerances=dict(cube_mm=CUBE_MM, cube_deg=CUBE_DEG, bin_mm=BIN_MM))


def overlay(rgb: np.ndarray, cam: dict, target: dict, status: dict | None = None, m: dict | None = None) -> np.ndarray:
    """RGB picture with the target outlines (green = in place, amber = not yet) and arrows to the targets."""
    from visor.hw.calibrate import project
    from visor.sim.randomize import SceneConfig
    img = rgb.copy()
    ol = outlines(SceneConfig.from_dict(target))
    st = {(o["kind"], o["i"]): o for o in (status or {}).get("objects", [])}
    for kind, polys in (("bin", ol["bins"]), ("cube", ol["cubes"])):
        for i, pw in enumerate(polys):
            o = st.get((kind, i))
            col = (60, 220, 60) if (o and o["ok"]) else (255, 176, 0)
            uv = project(cam, pw).astype(np.int32)
            cv2.polylines(img, [uv], True, (0, 0, 0), 5 if kind == "bin" else 4, cv2.LINE_AA)
            cv2.polylines(img, [uv], True, col, 3 if kind == "bin" else 2, cv2.LINE_AA)
            c = uv.mean(0).astype(int)
            if o and o["ok"]:
                cv2.putText(img, "OK", (int(c[0]) - 9, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(img, "OK", (int(c[0]) - 9, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            elif m is not None and o and o.get("found"):
                src = (m["cube_xy"] if kind == "cube" else m["bin_xy"])[i]
                z = CUBE if kind == "cube" else 0.03
                a = project(cam, np.array([[src[0], src[1], z]]))[0].astype(int)
                cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in c), (255, 176, 0), 2,
                                cv2.LINE_AA, tipLength=0.25)
    if status is not None:
        txt = f"{status['n_ok']}/{status['n']} in place" + ("  -  READY" if status["placed"] else "")
        cv2.rectangle(img, (8, 8), (16 + 11 * len(txt), 40), (0, 0, 0), -1)
        cv2.putText(img, txt, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (60, 220, 60) if status["placed"] else (255, 176, 0), 2, cv2.LINE_AA)
    return img


def perturbed(target: dict, rng: np.random.Generator, kind: str, i: int, mm: float = 0.0, deg: float = 0.0) -> dict:
    """``target`` with one object moved by ``mm`` in a random direction (and a cube turned by ``deg``)."""
    import copy
    t = copy.deepcopy(target)
    a = rng.uniform(0, 2 * math.pi)
    key = "cube_xy" if kind == "cube" else "bin_xy"
    t[key][i] = [t[key][i][0] + mm / 1000 * math.cos(a), t[key][i][1] + mm / 1000 * math.sin(a)]
    if kind == "cube":
        t["cube_yaw"][i] += math.radians(deg)
    return t


def swapped(target: dict, a: int, b: int) -> dict:
    import copy
    t = copy.deepcopy(target)
    t["cube_xy"][a], t["cube_xy"][b] = t["cube_xy"][b], t["cube_xy"][a]
    return t
