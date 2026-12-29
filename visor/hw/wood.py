"""New position of the overhead camera from the table's own wood grain.

Two pictures of the same table, camera moved in between: patches of grain are matched, their table coordinates are known
from the old camera position, and the new position follows from where they appear now. No board, nothing to touch."""
from __future__ import annotations

import time

import cv2
import numpy as np

from visor.hw.calibrate import CV_TO_MJ

PATCH, SEARCH = 20, 8


def _grain(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 12)
    s = np.sqrt(cv2.GaussianBlur(g * g, (0, 0), 12)) + 2
    return np.clip(128 + 45 * g / s, 0, 255).astype(np.uint8)


def _match(a: np.ndarray, b: np.ndarray, H: np.ndarray):
    """(points in a, points in b, sub-pixel) of patches that look the same once ``a`` is warped by ``H``."""
    h, w = b.shape
    warp, inside = cv2.warpPerspective(a, H, (w, h)), cv2.warpPerspective(np.full_like(a, 255), H, (w, h))
    P, Q, m = [], [], PATCH + SEARCH
    for y in range(m, h - m, 12):
        for x in range(m, w - m, 12):
            if inside[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1].min() < 255:
                continue
            c = cv2.matchTemplate(b[y - m:y + m + 1, x - m:x + m + 1], warp[y - PATCH:y + PATCH + 1, x - PATCH:x + PATCH + 1],
                                  cv2.TM_CCOEFF_NORMED)
            _, v, _, (i, j) = cv2.minMaxLoc(c)
            if v < 0.6 or not (0 < i < 2 * SEARCH and 0 < j < 2 * SEARCH):
                continue
            dx = (c[j, i - 1] - c[j, i + 1]) / (2 * (c[j, i - 1] + c[j, i + 1] - 2 * v))
            dy = (c[j - 1, i] - c[j + 1, i]) / (2 * (c[j - 1, i] + c[j + 1, i] - 2 * v))
            P.append((x, y))
            Q.append((x + i - SEARCH + dx, y + j - SEARCH + dy))
    if not P:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return cv2.perspectiveTransform(np.float64(P)[None], np.linalg.inv(H))[0], np.float64(Q)


def register(old: np.ndarray, table: dict, new: np.ndarray, intr: dict) -> dict:
    """``old``/``new``: RGB pictures; ``table``: R, pos of the old camera (table.yaml); ``intr``: K, dist (camera.yaml)."""
    K, D = np.asarray(intr["K"], float), np.asarray(intr["dist"], float)
    a, b = _grain(old), _grain(new)
    s = cv2.SIFT_create(12000, contrastThreshold=0.005)
    (ka, da), (kb, db) = s.detectAndCompute(a, None), s.detectAndCompute(b, None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.85 * y.distance]
    fail = dict(name="table", ok=False)
    if len(m) < 20:
        return dict(fail, error="the two pictures show too little of the same table")
    H, inl = cv2.findHomography(np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m]), cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 20:
        return dict(fail, error="the two pictures could not be matched")
    for _ in range(2):
        P, Q = _match(a, b, H)
        if len(P) < 60:
            return dict(fail, error=f"only {len(P)} patches of wood match")
        H = cv2.findHomography(P, Q, cv2.RANSAC, 2.0)[0]
    R0, p0 = np.asarray(table["R"], float), np.asarray(table["pos"], float)
    u = cv2.undistortPoints(P[:, None], K, D)[:, 0]
    d = np.c_[u, np.ones(len(u))] @ CV_TO_MJ.T @ R0.T
    W = p0 - d * (p0[2] / d[:, 2])[:, None]
    W[:, 2] = 0
    ok, rv, tv, i = cv2.solvePnPRansac(W, Q, K, D, reprojectionError=1.5, iterationsCount=1000, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or len(i) < 60:
        return dict(fail, error="no camera position fits the matches (did the table or the bins move?)")
    i = i.ravel()
    rv, tv = cv2.solvePnPRefineLM(W[i], Q[i], K, D, rv, tv)
    err = np.linalg.norm(cv2.projectPoints(W[i], rv, tv, K, D)[0][:, 0] - Q[i], axis=1)
    # how well is the table map pinned down? leave out the matches around random places and solve again
    G = np.array([[x, y, 0.0] for x in (-0.25, 0, 0.25) for y in (-0.05, 0.07, 0.19)])
    g0, rng, dev = cv2.projectPoints(G, rv, tv, K, D)[0][:, 0], np.random.default_rng(0), []
    for _ in range(40):
        k = i[np.linalg.norm(Q[i] - Q[rng.choice(i)], axis=1) > 150]
        if len(k) < 20:
            continue
        k = rng.choice(k, len(k) // 2, replace=False)
        r2, t2 = cv2.solvePnPRefineLM(W[k], Q[k], K, D, rv.copy(), tv.copy())
        dev.append(np.linalg.norm(cv2.projectPoints(G, r2, t2, K, D)[0][:, 0] - g0, axis=1))
    R = cv2.Rodrigues(rv)[0]
    pos = (-R.T @ tv).ravel()
    mm = float(np.percentile(dev, 90) * 1000 * pos[2] / K[0, 0]) if dev else 99.0
    good = err.mean() < 0.8 and mm < 3.0
    return dict(name="table", ok=bool(good), R=(R.T @ CV_TO_MJ).tolist(), pos=pos.tolist(),
                residuals=dict(markers=0, patches=int(len(i)), reproj_px_mean=float(err.mean()), reproj_px_max=float(err.max()),
                               table_mm_90=round(mm, 2)),
                method="wood grain", time=time.strftime("%Y-%m-%d %H:%M:%S"),
                error="" if good else f"not accurate enough ({err.mean():.2f} px, {mm:.1f} mm)")


# ---------------------------------------------------------------------- a mount that sags a little
REF, REF_TABLE = "camera_ref.png", "camera_ref.yaml"       # picture taken when table.yaml was made, and a copy of table.yaml
MAX_MM = 150.0                                             # ``register`` refuses by itself when it is not sure (< 3 mm on the table)


def save_reference(calib_dir, rgb: np.ndarray) -> None:
    cv2.imwrite(str(calib_dir / REF), rgb[..., ::-1])
    (calib_dir / REF_TABLE).write_bytes((calib_dir / "table.yaml").read_bytes())


def follow(calib_dir, cam: dict, rgb: np.ndarray) -> tuple[dict | None, float, str]:
    """(camera parameters as the camera hangs NOW, how far the picture moved in mm on the table, "" or what is wrong).
    Without a reference picture that belongs to the present table.yaml the parameters come back unchanged."""
    import yaml
    p, t = calib_dir / REF, calib_dir / REF_TABLE
    if not (p.exists() and t.exists() and t.read_bytes() == (calib_dir / "table.yaml").read_bytes()):
        return cam, 0.0, "no reference picture"
    r = register(cv2.imread(str(p))[..., ::-1].copy(), yaml.safe_load(t.read_text(encoding="utf-8")), rgb,
                 yaml.safe_load((calib_dir / "camera.yaml").read_text(encoding="utf-8")))
    if not r["ok"]:
        return None, 99.0, r["error"]
    from visor.perception.rgb_estimator import RGBEstimator
    new = dict(cam, R=np.asarray(r["R"], float), pos=np.asarray(r["pos"], float))
    g = np.array([[u, v] for u in (0.2, 0.5, 0.8) for v in (0.25, 0.5, 0.8)]) * [cam["w"], cam["h"]]
    mm = 1000 * float(np.linalg.norm(RGBEstimator(cam).ray_plane(g, 0.0) - RGBEstimator(new).ray_plane(g, 0.0), axis=1).max())
    return (new, mm, "") if mm <= MAX_MM else (None, mm, f"the camera was moved by {mm:.0f} mm")
