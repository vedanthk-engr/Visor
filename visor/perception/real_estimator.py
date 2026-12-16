"""Real-camera perception (Stage 6): RGB only (+ depth when a depth camera / the Mock depth stream is present).

Same output as :class:`~visor.perception.state_estimator.StateEstimator` (base-frame positions, yaw, visible, held,
sorted, observation age) and the same occlusion memory, held-cube identity logic and active-perception hooks — it
subclasses it and only replaces the geometry front end when there is no depth:

1. undistort (calibrated distortion), colour segmentation — per-colour hue/saturation windows from
   ``calib/colors.yaml`` (lighting-normalised, re-calibratable in 30 s), fallback to the v1 chromaticity rules;
2. objects lie on the known table plane: each colour blob is explained by the projected silhouette of the known
   object (25 mm cube / 88 x 88 x 30 mm bin) — (x, y, yaw) maximise silhouette IoU, initialised by ray-plane
   intersection of the blob centroid. Two height hypotheses for cubes: on the table / bin floor, or resting on a bin
   rim (z + 30 mm); the better IoU wins, so the strict "sorted" check (inside the footprint AND below the rim) also
   works without depth;
3. partial blobs (jaw over the cube: < 55 % of the fitted silhouette visible) keep the remembered pose, as in v1;
4. the wrist marker is located by ray-plane intersection at its forward-kinematics height (``z_hint``).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import minimize

from visor.perception.state_estimator import CUBE_HALF, PARTIAL_FRAC, StateEstimator, chroma_masks

COLORS = ["red", "green", "blue"]
BIN_HALF, BIN_H, BIN_FLOOR = 0.044, 0.030, 0.002
RIM_Z = BIN_H                    # bottom of a cube resting on a rim


def box_corners(c, half_xy, h, yaw) -> np.ndarray:
    """8 corners of a box with bottom-centre c (world), half extents half_xy, height h, yaw."""
    cs, sn = math.cos(yaw), math.sin(yaw)
    out = []
    for dz in (0.0, h):
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            x, y = sx * half_xy, sy * half_xy
            out.append([c[0] + cs * x - sn * y, c[1] + sn * x + cs * y, c[2] + dz])
    return np.array(out)


class RealEstimator(StateEstimator):
    def __init__(self, cam: dict, base_pose=(0.0, 0.22, 0.0), colors: dict | None = None):
        super().__init__(cam, base_pose)
        self.colors = colors
        self.px_off = float(cam.get("px_offset", 0.5))
        d = cam.get("dist")
        self._undist = None
        if d is not None and np.any(np.abs(np.asarray(d)) > 1e-6):
            K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
            self._undist = cv2.initUndistortRectifyMap(K, np.asarray(d, float), None, K, (cam["w"], cam["h"]),
                                                       cv2.CV_32FC1)
        self.last_fit: dict = {}

    # ------------------------------------------------------------------ image front end
    def prep(self, rgb: np.ndarray) -> np.ndarray:
        if self._undist is not None:
            return cv2.remap(rgb, self._undist[0], self._undist[1], cv2.INTER_LINEAR)
        return rgb

    def project(self, pw: np.ndarray) -> np.ndarray:
        pc = (np.asarray(pw) - self.cam["pos"]) @ self.cam["R"]
        u = self.cam["fx"] * pc[..., 0] / -pc[..., 2] + self.cam["cx"] - self.px_off
        v = -self.cam["fy"] * pc[..., 1] / -pc[..., 2] + self.cam["cy"] - self.px_off
        return np.stack([u, v], -1)

    def ray_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        uv = np.atleast_2d(uv).astype(float)
        d = np.c_[(uv[:, 0] - self.cam["cx"] + self.px_off) / self.cam["fx"],
                  -(uv[:, 1] - self.cam["cy"] + self.px_off) / self.cam["fy"], -np.ones(len(uv))]
        dw = d @ self.cam["R"].T
        t = (z - self.cam["pos"][2]) / dw[:, 2]
        return self.cam["pos"] + t[:, None] * dw

    def masks(self, rgb: np.ndarray) -> dict:
        if not self.colors:
            return chroma_masks(rgb)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        H, S, V = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
        base = chroma_masks(rgb)
        out = {}
        for name in ("red", "green", "blue", "magenta"):
            c = self.colors.get(name, {})
            if "hue_mean" not in c:
                out[name] = base[name]
                continue
            w = max(7.0, 3.0 * c["hue_std"])
            dh = np.abs(((H - c["hue_mean"] + 90) % 180) - 90)
            out[name] = (dh < w) & (S > 0.6 * c["sat_p10"]) & (V > 0.5 * c["val_p10"])
        return out

    # ------------------------------------------------------------------ silhouette fitting
    def _silhouette_iou(self, comp_roi, roi, corners) -> tuple[float, float]:
        x0, y0 = roi[0], roi[1]
        uv = self.project(corners) - [x0, y0]
        hull = cv2.convexHull(np.round(uv * 4).astype(np.int32))      # 2 bits sub-pixel
        sil = np.zeros_like(comp_roi, np.uint8)
        cv2.fillConvexPoly(sil, hull, 1, lineType=cv2.LINE_8, shift=2)
        sil = sil.astype(bool)
        inter = np.logical_and(sil, comp_roi).sum()
        union = np.logical_or(sil, comp_roi).sum()
        return inter / max(union, 1), float(sil.sum())

    def _fit(self, comp: np.ndarray, half: float, h: float, z0s, yaw_free: bool, init_yaw: float = 0.0):
        ys, xs = np.nonzero(comp)
        pad = 25
        roi = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(comp.shape[1], xs.max() + pad + 1),
               min(comp.shape[0], ys.max() + pad + 1))
        comp_roi = comp[roi[1]:roi[3], roi[0]:roi[2]]
        uv_c = np.array([xs.mean(), ys.mean()])
        best = None
        cands = []
        for z0 in z0s:
            p0 = self.ray_plane(uv_c, z0 + h / 2)[0][:2]

            def cost(p):
                yaw = p[2] if yaw_free else 0.0
                iou, _ = self._silhouette_iou(comp_roi, roi, box_corners([p[0], p[1], z0], half, h, yaw))
                return 1.0 - iou
            starts = [np.r_[p0, init_yaw + k * math.pi / 8] for k in ((0, 1, 2, 3) if yaw_free else (0,))]
            for s in starts:
                r = minimize(cost, s, method="Nelder-Mead",
                             options=dict(xatol=2e-4, fatol=1e-3, maxiter=160,
                                          initial_simplex=[s, s + [0.004, 0, 0], s + [0, 0.004, 0], s + [0, 0, 0.12]]))
                if best is None or r.fun < best[0]:
                    _, area = self._silhouette_iou(comp_roi, roi, box_corners([r.x[0], r.x[1], z0], half, h,
                                                                             r.x[2] if yaw_free else 0.0))
                    best = (r.fun, r.x.copy(), z0, area)
            cands.append(best)
            best = None
        return self._choose(cands)

    def _choose(self, cands):
        """Pick the height hypothesis: a rim hypothesis only if the fitted centre is over a bin wall and its IoU beats
        the table/floor hypothesis by a margin (otherwise a cube next to a bin reads as 'on the rim')."""
        ok = []
        for c in cands:
            if c[2] >= RIM_Z - 1e-6 and self.bins_world is not None:
                d = np.max(np.abs(self.bins_world - c[1][:2]), axis=1)
                if not np.any(np.abs(d - (BIN_HALF - 0.002)) < CUBE_HALF + 0.004):
                    continue
            ok.append(c)
        ok = ok or cands
        low = [c for c in ok if c[2] < RIM_Z - 1e-6]
        rim = [c for c in ok if c[2] >= RIM_Z - 1e-6]
        if low and rim:
            return rim[0] if rim[0][0] < low[0][0] - 0.05 else low[0]
        return min(ok, key=lambda c: c[0])   # (1 - IoU, [x, y, yaw], z0, silhouette area px)

    # ------------------------------------------------------------------ detectors (depth-free paths)
    def detect_bins(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> np.ndarray | None:
        if depth is not None:
            return super().detect_bins(rgb, depth)
        rgb = self.prep(rgb)
        masks = self.masks(rgb)
        out = np.full((3, 2), np.nan)
        self.bin_px_new = np.zeros(3)
        exp_px = (2 * BIN_HALF * self.cam["fx"] / self.cam["pos"][2]) ** 2
        for j, c in enumerate(COLORS):
            best = None
            for comp in self._components(masks[c], 40):
                # a bin is a ring: fill it (convex hull) so the silhouette of the solid box explains it
                ys, xs = np.nonzero(comp)
                hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32))
                filled = np.zeros(comp.shape, np.uint8)
                cv2.fillConvexPoly(filled, hull, 1)
                if filled.sum() < 0.3 * exp_px:
                    continue                                  # a cube, not a bin
                if best is None or filled.sum() > best.sum():
                    best = filled.astype(bool)
            if best is None:
                continue
            f = self._fit(best, BIN_HALF, BIN_H, (0.0,), yaw_free=False)
            out[j] = f[1][:2]
            self.bin_px_new[j] = float(best.sum())
        self.bin_xy_new = out.copy()
        if np.isnan(out).any():
            return None
        self.bins_world = out
        self.bin_px = self.bin_px_new.copy()
        return out

    def _bin_wall_px(self, shape) -> np.ndarray:
        """Pixels of the bin walls (so a cube blob of the same colour is not merged with its bin)."""
        m = np.zeros(shape, np.uint8)
        if self.bins_world is None:
            return m.astype(bool)
        for c in self.bins_world:
            outer = self.project(box_corners([c[0], c[1], 0.0], BIN_HALF + 0.002, BIN_H, 0.0))
            # visible bin floor = projection of the inner floor rectangle; everything else inside the outer
            # silhouette is wall (top rims and the inner faces of the far walls seen through the opening)
            floor = self.project(box_corners([c[0], c[1], BIN_FLOOR], BIN_HALF - 0.0045, 0.0, 0.0))[:4]
            o = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(o, cv2.convexHull(np.round(outer).astype(np.int32)), 1)
            i = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(i, cv2.convexHull(np.round(floor).astype(np.int32)), 1)
            i = cv2.erode(i, np.ones((3, 3), np.uint8))
            m |= (o & (1 - i))
        return m.astype(bool)

    def detect_cubes(self, rgb: np.ndarray, depth: np.ndarray | None = None, P: np.ndarray | None = None):
        if depth is not None:
            return super().detect_cubes(rgb, depth, P)
        rgb = self.prep(rgb)
        masks = self.masks(rgb)
        walls = self._bin_wall_px(rgb.shape[:2])
        pos = np.full((3, 3), np.nan)
        yaw = np.zeros(3)
        vis = np.zeros(3, bool)
        self.last_partial = np.zeros(3, bool)
        self.last_top_xy = [None, None, None]
        self.last_fit = {}
        for i, c in enumerate(COLORS):
            m = masks[c] & ~walls
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
            comps = self._components(m, 10)
            if not comps:
                continue
            # candidates: the 3 largest blobs of this colour that are not much bigger than a cube; the one best
            # explained by a cube silhouette wins (a leftover bin-wall fragment can be larger than a half-hidden cube)
            exp_px = (2 * CUBE_HALF * self.cam["fx"] / self.cam["pos"][2]) ** 2 * 2.0     # top + visible sides
            comps = [x for x in sorted(comps, key=lambda x: -x.sum())[:3] if x.sum() < 3.0 * exp_px] or comps[:1]
            f, comp = None, None
            for cmp_ in comps:
                uv = np.argwhere(cmp_)[:, ::-1].mean(0)
                p_tab = self.ray_plane(uv, CUBE_HALF)[0]
                z0s = [0.0]
                if self.bins_world is not None:
                    d = np.max(np.abs(self.bins_world - p_tab[:2]), axis=1)
                    if d.min() < BIN_HALF + 0.03:
                        z0s = [BIN_FLOOR, RIM_Z]            # near a bin: on its floor, or resting on its rim
                fc = self._fit(cmp_, CUBE_HALF, 2 * CUBE_HALF, z0s, yaw_free=True)
                if f is None or self._cand_cost(i, fc) < self._cand_cost(i, f):
                    f, comp = fc, cmp_
            err, (x, y, yw), z0, area = f
            frac = comp.sum() / max(area, 1.0)
            if self._far_from_memory(i, f) and (err > 0.3 or frac < 0.8):
                continue        # a resting cube does not jump: weak evidence far from memory = not seen this frame
            pos[i] = [x, y, z0 + CUBE_HALF]
            yaw[i] = ((yw + math.pi / 4) % (math.pi / 2)) - math.pi / 4
            vis[i] = True
            self.last_partial[i] = frac < PARTIAL_FRAC or err > 0.45
            self.last_fit[i] = dict(iou=1 - err, frac=float(frac), z0=z0)
            # points of the visible part on the cube's top plane (for the "inside remembered footprint" test)
            pts = np.argwhere(comp)[:, ::-1][:: max(1, int(comp.sum() // 200))]
            self.last_top_xy[i] = self.ray_plane(pts, z0 + 2 * CUBE_HALF)[:, :2]
        return pos, yaw, vis

    def _far_from_memory(self, i: int, f, gate: float = 0.06) -> bool:
        mem = self.last_cube_world[i]
        if np.isnan(mem).any() or self.last_held == i:
            return False
        return float(np.hypot(f[1][0] - mem[0], f[1][1] - mem[1])) > gate

    def _cand_cost(self, i: int, f) -> float:
        """Blob selection: silhouette misfit, plus a penalty for implying that a resting cube jumped > 6 cm."""
        return f[0] + (0.5 if self._far_from_memory(i, f) else 0.0)

    def detect_marker(self, rgb: np.ndarray, depth: np.ndarray | None = None, P: np.ndarray | None = None,
                      z_hint: float | None = None) -> np.ndarray | None:
        if depth is not None:
            return super().detect_marker(rgb, depth, P)
        if z_hint is None:
            return None
        rgb = self.prep(rgb)
        m = self.masks(rgb)["magenta"]
        comps = self._components(m, 12)
        if not comps:
            return None
        comp = max(comps, key=lambda x: x.sum())
        uv = np.argwhere(comp)[:, ::-1].mean(0)
        return self.ray_plane(uv, z_hint)[0]

    def backproject(self, depth):
        return None if depth is None else super().backproject(depth)
