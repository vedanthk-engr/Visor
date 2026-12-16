"""Compiled per-pixel front end of the perception pipeline (v3).

One pass over the image does what v2 did in ~10 whole-image numpy passes: back-projection, colour classification and the
bin-wall mask. The rules and thresholds are v2's (:func:`visor.perception.state_estimator.chroma_masks`,
``_bin_wall_mask``); ``tests/test_v3_fast.py`` checks that both give the same result.
"""
from __future__ import annotations

import numpy as np
from numba import njit

RED, GREEN, BLUE, MAGENTA = 1, 2, 3, 4


@njit(cache=True, fastmath=False, nogil=True)
def classify(rgb, depth, xn, yn, R, pos, bins, P, lab, wall):
    """Fill ``P`` (H,W,3 world points), ``lab`` (H,W bit mask: 1 red, 2 green, 4 blue, 8 magenta) and ``wall`` (H,W)."""
    H, W = depth.shape
    nb = bins.shape[0]
    for v in range(H):
        for u in range(W):
            z = float(depth[v, u])
            cx, cy, cz = xn[v, u] * z, yn[v, u] * z, -z
            x = R[0, 0] * cx + R[0, 1] * cy + R[0, 2] * cz + pos[0]
            y = R[1, 0] * cx + R[1, 1] * cy + R[1, 2] * cz + pos[1]
            h = R[2, 0] * cx + R[2, 1] * cy + R[2, 2] * cz + pos[2]
            P[v, u, 0], P[v, u, 1], P[v, u, 2] = x, y, h
            r0, g0, b0 = float(rgb[v, u, 0]), float(rgb[v, u, 1]), float(rgb[v, u, 2])
            k = 0
            if max(r0, g0, b0) > 22.0:
                s = r0 + g0 + b0 + 1e-3
                r, g, b = r0 / s, g0 / s, b0 / s
                if r > 0.50 and r - g > 0.22 and r - b > 0.22:
                    k |= 1
                if g > 0.45 and g - r > 0.15 and g - b > 0.15:
                    k |= 2
                if b > 0.45 and b - r > 0.18 and b - g > 0.08:
                    k |= 4
                if r > 0.36 and b > 0.33 and g < 0.22:
                    k |= 8
            lab[v, u] = k
            w = 0
            if k and h > 0.004:
                for j in range(nb):
                    d = max(abs(x - bins[j, 0]), abs(y - bins[j, 1]))
                    if 0.0365 < d < 0.050:
                        w = 1
                        break
            wall[v, u] = w


class FrontEnd:
    """Per-estimator buffers + a one-frame cache, so every detector called on the same frame shares one pass."""

    def __init__(self, cam: dict, xn: np.ndarray, yn: np.ndarray):
        self.R, self.pos = np.ascontiguousarray(cam["R"], float), np.ascontiguousarray(cam["pos"], float)
        self.xn, self.yn = np.ascontiguousarray(xn), np.ascontiguousarray(yn)
        self._key = None

    def __call__(self, rgb: np.ndarray, depth: np.ndarray, bins_world: np.ndarray | None):
        bins = np.zeros((0, 2)) if bins_world is None else np.ascontiguousarray(bins_world, float)
        k = self._key
        if k is not None and k[0] is rgb and k[1] is depth and np.array_equal(k[2], bins):
            return self._out
        h, w = depth.shape
        P, lab, wall = np.empty((h, w, 3)), np.empty((h, w), np.uint8), np.empty((h, w), np.uint8)
        classify(np.ascontiguousarray(rgb), np.ascontiguousarray(depth, np.float64), self.xn, self.yn, self.R, self.pos,
                 bins, P, lab, wall)
        self._key, self._out = (rgb, depth, bins.copy()), (P, lab, wall)
        return self._out
