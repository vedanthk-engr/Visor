"""Compiled building blocks of the RGB-only estimators: colour labelling and silhouette fitting.

``fit_box`` explains the outline of a colour blob by the projected silhouette of a known box standing on a known plane.
It minimises the signed distance between outline points and the silhouette polygon over (x, y, yaw, outline bias) with a
robust Gauss-Newton, and returns the covariance of the solution, i.e. how well the visible part of the outline pins the
object down. Occluded parts of the outline are simply left out.
"""
from __future__ import annotations

import numpy as np
from numba import njit

# chromaticity rules after white balance: own share >, own - other1 >, own - other2 >   (red, green, blue), magenta apart
RULES = np.array([[0.46, 0.19, 0.19], [0.42, 0.11, 0.12], [0.42, 0.15, 0.06]])


@njit(cache=True, nogil=True)
def label(rgb, wb, rules, min_v, out):
    """``out`` (H,W) bit mask: 1 red, 2 green, 4 blue, 8 magenta. ``wb``: white-balance factors."""
    H, W = out.shape
    w0, w1, w2 = wb[0], wb[1], wb[2]
    for v in range(H):
        for u in range(W):
            r, g, b = rgb[v, u, 0] * w0, rgb[v, u, 1] * w1, rgb[v, u, 2] * w2
            k = 0
            if max(r, g, b) > min_v:
                s = r + g + b + 1e-3
                if r > rules[0, 0] * s:
                    if r - g > rules[0, 1] * s and r - b > rules[0, 2] * s:
                        k = 1
                if g > rules[1, 0] * s:
                    if g - r > rules[1, 1] * s and g - b > rules[1, 2] * s:
                        k = 2
                if b > rules[2, 0] * s:
                    if b - r > rules[2, 1] * s and b - g > rules[2, 2] * s:
                        k = 4
                if r > 0.36 * s and b > 0.33 * s and g < 0.23 * s:
                    k = 8
            out[v, u] = k


@njit(cache=True, nogil=True)
def label_surface(blur, ref, rgb, lim, cube_red, roi):
    """Colour labels on a wooden table (real rig), in one pass: colour of every pixel relative to the bare table around it.
    Returns (labels 1 red / 2 green / 4 blue, pale green, pale blue, red enough for a bin, red enough for a cube)."""
    H, W = roi.shape
    f = np.float32
    lab, pg, pb = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    br, tr = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for v in range(H):
        for u in range(W):
            r, g, b = f(blur[v, u, 0]) / ref[v, u, 0], f(blur[v, u, 1]) / ref[v, u, 1], f(blur[v, u, 2]) / ref[v, u, 2]
            s = f(f(f(r + g) + b) + f(1e-6))
            r, g, b = f(r / s), f(g / s), f(b / s)
            red, green, blue = min(f(r - g), f(r - b)), min(f(g - r), f(g - b)), min(f(b - r), f(b - g))
            br[v, u], tr[v, u] = red > f(0.08), red > cube_red
            if not roi[v, u]:
                continue
            bg = f(b - g)
            if f(g - r) > f(0.08) and bg < f(0.03) and bg > f(-0.05) and rgb[v, u, 1] > 150:
                pg[v, u] = 1
            if max(rgb[v, u, 0], rgb[v, u, 1], rgb[v, u, 2]) > 40:
                lab[v, u] = (1 if red > lim[0] else 0) | (2 if green > lim[1] else 0) | (4 if blue > lim[2] else 0)
                pb[v, u] = 1 if f(b - r) > f(0.15) and bg > f(0.01) and not pg[v, u] else 0
    return lab, pg, pb, br, tr


@njit(cache=True, nogil=True)
def _hull(P, n, out):
    """Convex hull (monotone chain) of P[:n]; returns the number of vertices in ``out`` (counter-clockwise in x, y)."""
    idx = np.argsort(P[:n, 0] + 1e-9 * P[:n, 1])
    k = 0
    for ii in range(n):
        p = P[idx[ii]]
        while k >= 2 and (out[k - 1, 0] - out[k - 2, 0]) * (p[1] - out[k - 2, 1]) - (out[k - 1, 1] - out[k - 2, 1]) * (p[0] - out[k - 2, 0]) <= 1e-12:
            k -= 1
        out[k] = p
        k += 1
    t = k + 1
    for jj in range(n - 1):
        p = P[idx[n - 2 - jj]]
        while k >= t and (out[k - 1, 0] - out[k - 2, 0]) * (p[1] - out[k - 2, 1]) - (out[k - 1, 1] - out[k - 2, 1]) * (p[0] - out[k - 2, 0]) <= 1e-12:
            k -= 1
        out[k] = p
        k += 1
    return k - 1


@njit(cache=True, nogil=True)
def silhouette(x, y, yaw, z0, half, h, R, t, f, out, buf):
    """Silhouette polygon (normalised image coordinates times f) of a box on a camera with world->camera R, t."""
    cs, sn = np.cos(yaw), np.sin(yaw)
    n = 0
    for dz in (0.0, h):
        for k in range(4):
            sx = half if k in (0, 1) else -half
            sy = half if k in (0, 3) else -half
            X, Y, Z = x + cs * sx - sn * sy - t[0], y + sn * sx + cs * sy - t[1], z0 + dz - t[2]
            a = R[0, 0] * X + R[1, 0] * Y + R[2, 0] * Z
            b = R[0, 1] * X + R[1, 1] * Y + R[2, 1] * Z
            c = -(R[0, 2] * X + R[1, 2] * Y + R[2, 2] * Z)
            if c < 0.01:
                return 0
            buf[n, 0], buf[n, 1] = f * a / c, -f * b / c
            n += 1
    return _hull(buf, n, out)


@njit(cache=True, nogil=True)
def _dist(px, py, poly, m):
    """Signed distance of a point to a convex polygon (positive outside)."""
    best, inside = 1e18, True
    for k in range(m):
        ax, ay = poly[k, 0], poly[k, 1]
        j = k + 1 if k + 1 < m else 0
        ex, ey = poly[j, 0] - ax, poly[j, 1] - ay
        wx, wy = px - ax, py - ay
        L = ex * ex + ey * ey + 1e-12
        s = min(1.0, max(0.0, (wx * ex + wy * ey) / L))
        d = (wx - s * ex) ** 2 + (wy - s * ey) ** 2
        if d < best:
            best = d
        if ex * wy - ey * wx < 0:
            inside = False
    return -np.sqrt(best) if inside else np.sqrt(best)


@njit(cache=True, nogil=True)
def _residuals(p, pts, z0, half, h, R, t, f, r, poly, buf):
    m = silhouette(p[0], p[1], p[2], z0, half, h, R, t, f, poly, buf)
    if m < 3:
        return False
    for i in range(len(pts)):
        r[i] = _dist(pts[i, 0], pts[i, 1], poly, m) + p[3]
    return True


@njit(cache=True, nogil=True)
def fit_box(pts, x0, z0, half, h, R, t, f, yaw_free, bias0, bias_sig, c_rob, iters):
    """Fit (x, y, yaw, bias) to outline points ``pts`` (N,2: ideal image coordinates relative to the principal point).

    ``bias`` (px) is how far the true edge lies outside the outline pixels (mask erosion), with prior bias0 +- bias_sig.
    Returns (params (4,), robust rms px, covariance (4,4), share of inliers)."""
    n = len(pts)
    p = x0.copy()
    poly, buf = np.empty((20, 2)), np.empty((8, 2))
    r, rp, J = np.empty(n), np.empty(n), np.empty((n, 4))
    step = np.array([2e-4, 2e-4, 5e-3, 1.0])
    A, g = np.zeros((4, 4)), np.zeros(4)
    w = np.ones(n)
    lam = 1e-4
    ok = _residuals(p, pts, z0, half, h, R, t, f, r, poly, buf)
    if not ok:
        return p, 1e3, np.eye(4), 0.0
    for it in range(iters):
        c = c_rob * (3.0 if it < 3 else 1.0)
        for i in range(n):
            a = abs(r[i]) / c
            w[i] = (1 - a * a) ** 2 if a < 1 else 0.0
        if w.sum() < 8:
            for i in range(n):
                w[i] = 1.0 / (1.0 + (r[i] / c) ** 2)
        for k in range(4):
            if k == 3:
                J[:, 3] = 1.0
                continue
            if k == 2 and not yaw_free:
                J[:, 2] = 0.0
                continue
            q = p.copy()
            q[k] += step[k]
            if not _residuals(q, pts, z0, half, h, R, t, f, rp, poly, buf):
                return p, 1e3, np.eye(4), 0.0
            for i in range(n):
                J[i, k] = (rp[i] - r[i]) / step[k]
        A[:] = 0.0
        g[:] = 0.0
        for i in range(n):
            for a1 in range(4):
                g[a1] += w[i] * J[i, a1] * r[i]
                for b1 in range(4):
                    A[a1, b1] += w[i] * J[i, a1] * J[i, b1]
        A[3, 3] += 1.0 / bias_sig ** 2
        g[3] += (p[3] - bias0) / bias_sig ** 2
        for a1 in range(4):
            A[a1, a1] += lam * A[a1, a1] + 1e-9
        if not yaw_free:
            A[2, 2] += 1.0
        dx = -np.linalg.solve(A, g)
        dx[0], dx[1] = min(0.02, max(-0.02, dx[0])), min(0.02, max(-0.02, dx[1]))
        dx[2] = min(0.4, max(-0.4, dx[2]))
        p = p + dx
        if not _residuals(p, pts, z0, half, h, R, t, f, r, poly, buf):
            return p, 1e3, np.eye(4), 0.0
        if it > 3 and abs(dx[0]) < 2e-5 and abs(dx[1]) < 2e-5 and abs(dx[2]) < 1e-3:
            break
    s2, sw, nin = 0.0, 0.0, 0
    for i in range(n):
        a = min(abs(r[i]), c_rob)
        s2 += a * a
        sw += 1.0
        nin += 1 if abs(r[i]) < c_rob else 0
    rms = np.sqrt(s2 / max(sw, 1.0))
    # outline pixels are correlated over ~3 px: the effective number of measurements is a third of the pixels
    cov = np.linalg.inv(A) * max(rms, 0.25) ** 2 * 3.0
    return p, rms, cov, nin / n


@njit(cache=True, nogil=True)
def near_hull(pts, hull, d):
    """Which points (N,2) lie within ``d`` of the outline of the convex polygon ``hull`` (M,2)."""
    out = np.zeros(len(pts), np.bool_)
    m = len(hull)
    for i in range(len(pts)):
        px, py = pts[i, 0], pts[i, 1]
        for k in range(m):
            ax, ay = hull[k, 0], hull[k, 1]
            bx, by = hull[(k + 1) % m, 0] - ax, hull[(k + 1) % m, 1] - ay
            L = bx * bx + by * by
            s = 0.0 if L < 1e-12 else min(1.0, max(0.0, ((px - ax) * bx + (py - ay) * by) / L))
            ex, ey = px - ax - s * bx, py - ay - s * by
            if ex * ex + ey * ey < d * d:
                out[i] = True
                break
    return out
