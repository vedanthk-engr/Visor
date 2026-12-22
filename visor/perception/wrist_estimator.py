"""Wrist camera perception (overhead_wrist only): where things are relative to the gripper, measured at the gripper.

The overhead camera knows where a cube is on the table, the encoders say where the gripper should be; both errors (base
calibration, encoder zeros, backlash, gravity sag) end up in the distance between finger and cube. The wrist camera sees
that distance directly. Every picture gives, in the planner's base frame as forward kinematics sees it:

* cubes      position, yaw and uncertainty of every visible cube (offset from the jaw axis in mm, distance, colour)
* bins       walls of the bins in view, so a release can be judged against the real rim
* held       share of the expected cube between the fingers that is really visible in the right colour
* landing    where the held cube would come to rest if the gripper opened now: inside, rim or outside

Same method as the overhead estimator: colour labels, then the projected silhouette of the known box is fitted to the
outline (lens distortion included). The height of the camera above the table is corrected from the apparent size of what
it sees. A small network (:mod:`visor.perception.wrist_net`) backs the geometry up where validation says it is better.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from visor.perception.geomfit import fit_box, near_hull
from visor.perception.rgb_estimator import BIN_FLOOR, BIN_H, BIN_HALF, RGBEstimator
from visor.perception.state_estimator import CUBE_HALF
from visor.perception.wrist_masks import GripperMask

# gripper frame used here: origin at the grasp point, axes (along the jaw, across the jaw, up); the model's site frame has
# "up" as its second axis
SITE_TO_JAW = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
HELD_LOCAL = np.array([0.0, 0.0, -0.0075])     # centre of a held cube in the gripper frame
NOMINAL_HELD_PX = np.array([150.371, 148.226])   # its picture with the mount exactly as in the CAD model (320 x 240)
INNER = 0.040                                  # half width of a bin's floor
LANDING = ("inside", "rim", "outside")


@dataclass
class WristObs:
    """Result of one wrist picture. Positions in the base frame (forward kinematics); ``offset`` in the gripper frame."""
    visible: np.ndarray                         # (3,) cube fitted in this picture
    pos: np.ndarray                             # (3,3) m, nan if not visible
    yaw: np.ndarray
    sigma: np.ndarray                           # (3,) m
    offset: np.ndarray                          # (3,2) m: from the jaw axis, along / across the jaw
    held: np.ndarray                            # (3,) probability that this cube sits between the fingers
    bin_xy: np.ndarray                          # (3,2) m, nan if not seen well enough
    bin_sigma: np.ndarray
    rim: int = -1                               # landing verdict of the held cube: index into LANDING, -1 = nothing held
    clear_mm: float = 0.0                       # free distance between the landing cube and the nearest wall
    target: int = -1                            # bin below the held cube
    dz: float = 0.0                             # estimated error of the gripper height (m)
    ms: float = 0.0
    extra: dict = field(default_factory=dict)


def landing(cube_xy: np.ndarray, yaw: float, bins: np.ndarray, sigma: float = 0.0) -> tuple[int, float, int]:
    """(verdict, clearance in m, bin) of a cube dropped at ``cube_xy`` next to bins at ``bins`` (3,2)."""
    if not np.isfinite(bins).all(1).any():
        return 2, -1.0, -1
    d = np.max(np.abs(np.where(np.isfinite(bins), bins, 9.0) - cube_xy), axis=1)
    j = int(np.argmin(d))
    e = CUBE_HALF * (abs(math.cos(yaw)) + abs(math.sin(yaw)))          # half extent along the walls
    clear = INNER - e - float(d[j]) - sigma
    if clear > 0:
        return 0, clear, j
    return (1 if d[j] < BIN_HALF + e else 2), clear, j


class WristEstimator(RGBEstimator):
    MIN_EDGE = 10

    def __init__(self, mount: dict, ik, net=None):
        """``net``: network that answers "what is held" (its other outputs lost against the geometry on validation)."""
        self.net = net
        super().__init__(dict(mount), (0.0, 0.0, 0.0), ik=None)
        self.mount_p, self.mount_R = SITE_TO_JAW.T @ np.asarray(mount["pos"], float), SITE_TO_JAW.T @ np.asarray(mount["R"], float)
        self.ik = ik
        self.mask = GripperMask(2, self.held_pixel() - NOMINAL_HELD_PX)
        self.dz, self.dz_n = 0.0, 0
        self.gm = self.mask.mask(0.45)
        self.held_mask = None
        self.depth_ok = np.ones(3, bool)

    def held_pixel(self) -> np.ndarray:
        """Where the centre of a held cube appears in the picture."""
        self.t, self.R = self.mount_p, self.mount_R
        return self.project(HELD_LOCAL)

    # ---- geometry of this picture
    def set_pose(self, q: np.ndarray) -> None:
        q = np.asarray(q, float)
        p, R = self.ik.fk(q[:5])
        self.g, self.Rg = np.asarray(p, float), np.asarray(R, float) @ SITE_TO_JAW
        self.t = np.ascontiguousarray(self.g + self.Rg @ self.mount_p + [0, 0, self.dz])
        self.R = np.ascontiguousarray(self.Rg @ self.mount_R)
        self.gm = self.mask.mask(q[5])
        self.joints = q

    def _near_arm(self, uv: np.ndarray) -> np.ndarray:
        h, w = self.gm.shape
        x = np.clip(np.asarray(uv)[:, 0].round().astype(int), 0, w - 1)
        y = np.clip(np.asarray(uv)[:, 1].round().astype(int), 0, h - 1)
        out = self.gm[y, x] > 0
        if self.held_mask is not None:
            out |= self.held_mask[y, x] > 0
        return out

    def _depth(self, pw) -> np.ndarray:
        return -((np.asarray(pw, float) - self.t) @ self.R)[..., 2]

    def _side(self, x, y) -> float:
        p = self.ray_plane(np.array([[x, y]], float), CUBE_HALF)[0]
        d = float(self._depth(p))
        return 2 * CUBE_HALF * self.f / d if d > 0.03 else 1e3

    def _box(self, c, yaw, z0, half, h) -> np.ndarray:
        cs, sn = math.cos(yaw), math.sin(yaw)
        return np.array([[c[0] + cs * a - sn * b, c[1] + sn * a + cs * b, z] for z in (z0, z0 + h)
                         for a, b in ((half, half), (half, -half), (-half, -half), (-half, half))])

    def _poly(self, P) -> np.ndarray | None:
        if (self._depth(P) < 0.02).any():
            return None
        return cv2.convexHull(self.project(P).astype(np.float32))

    # ---- held cube
    def _held(self, lab, jaw_q: float) -> tuple[np.ndarray, np.ndarray | None]:
        """Share of the expected silhouette of a cube between the fingers that shows colour i."""
        P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * CUBE_HALF + HELD_LOCAL
        hull = self._poly(P @ self.Rg.T + self.g + [0, 0, self.dz])
        out = np.zeros(3)
        if hull is None:
            return out, None
        m = np.zeros(lab.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
        core = (m > 0) & (self.gm == 0)
        n = int(core.sum())
        if n < 40:
            return out, m
        v = lab[core]
        for i in range(3):
            out[i] = float(np.count_nonzero(v & (1 << i))) / n
        return out, m

    def held_cube(self, lab, i: int) -> tuple[np.ndarray, float] | None:
        """Position (base frame) and yaw of the cube between the fingers. Fitted in the gripper frame: the camera is fixed
        to the gripper, so this measurement does not depend on the encoders at all."""
        x, y = np.meshgrid([-CUBE_HALF, CUBE_HALF], [-CUBE_HALF - 0.008, CUBE_HALF + 0.008])
        P = np.array([[a, b, HELD_LOCAL[2] + c] for a, b in zip(x.ravel(), y.ravel()) for c in (-0.016, 0.016)])
        hull = self._poly(P @ self.Rg.T + self.g + [0, 0, self.dz])
        if hull is None:
            return None
        m = ((lab >> i) & 1).astype(np.uint8)
        near = np.zeros_like(m)
        cv2.fillConvexPoly(near, np.round(hull).astype(np.int32), 1)
        near = cv2.dilate(near, np.ones((3, 3), np.uint8))
        bl = self._blobs_px(m & near, 40)
        if not bl:
            return None
        uv = self._outline(bl[0])
        inner = cv2.erode(near, np.ones((3, 3), np.uint8))
        ix, iy = uv[:, 0].astype(int), uv[:, 1].astype(int)
        ok = (self.gm[iy, ix] == 0) & (inner[iy, ix] > 0)
        if ok.sum() < 10:
            return None
        p, rms, cov, inl = fit_box(np.ascontiguousarray(self.ideal(uv[ok])), np.array([0.0, 0.0, 0.0, 0.3]), HELD_LOCAL[2] - CUBE_HALF,
                                   CUBE_HALF, 2 * CUBE_HALF, np.ascontiguousarray(self.mount_R), np.ascontiguousarray(self.mount_p), self.f,
                                   True, 0.3, 0.25, 2.0, 20)
        self.held_dbg = (p, rms, inl, uv[ok], near)
        if rms > 2.5 or inl < 0.5 or np.linalg.norm(p[:2]) > 0.014 or cov[1, 1] > 0.004 ** 2:
            return None
        c = self.g + self.Rg @ np.r_[0.5 * p[0], p[1], HELD_LOCAL[2]]        # along the jaw the fingers centre it
        return c[:2], float(p[2]) + math.atan2(self.Rg[1, 0], self.Rg[0, 0])

    # ---- bins
    def _bin(self, lab, j: int, prior: np.ndarray) -> tuple[np.ndarray, float] | None:
        box = self._box(prior, 0.0, 0.0, BIN_HALF, BIN_H)
        box[:, :2] = self._rot(box[:, :2], prior)
        if (self._depth(box) < 0.03).any():
            return None
        uv0 = self.project(box)
        if uv0[:, 0].max() < 8 or uv0[:, 1].max() < 8 or uv0[:, 0].min() > self.cam["w"] - 8 or uv0[:, 1].min() > self.cam["h"] - 8:
            return None
        m = ((lab >> j) & 1).astype(np.uint8)
        hull = cv2.convexHull(uv0.astype(np.float32))
        roi = np.zeros_like(m)
        cv2.fillConvexPoly(roi, np.round(hull).astype(np.int32), 1)
        if cv2.countNonZero(roi & (1 - self.gm)) < 0.5 * cv2.contourArea(hull):
            return None                                   # mostly outside the picture or behind the fingers: the overhead view is better
        roi = cv2.dilate(roi, np.ones((25, 25), np.uint8))
        m &= roi
        if self.held_mask is not None:
            m &= 1 - self.held_mask
        if np.count_nonzero(m) < 60:
            return None
        pts = cv2.findNonZero(m)
        h2 = cv2.convexHull(pts)
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        uv = np.concatenate([x.reshape(-1, 2) for x in c if len(x) > 12] or [np.zeros((0, 2))]).astype(float)
        if len(uv) < 25:
            return None
        uv = uv[near_hull(uv, h2.reshape(-1, 2).astype(np.float64), 2.0)]
        uv = uv[self._valid(uv)]
        if len(uv) < 20:
            return None
        # the fit works in a frame aligned with the bins (the base may be rotated)
        c0, s0 = math.cos(self.bin_yaw), math.sin(self.bin_yaw)
        Rz = np.array([[c0, -s0, 0], [s0, c0, 0], [0, 0, 1.0]])
        p, rms, cov, inl = fit_box(np.ascontiguousarray(self.ideal(uv)), np.r_[Rz[:2, :2].T @ prior, 0, 0.4], 0.0, BIN_HALF, BIN_H,
                                   np.ascontiguousarray(Rz.T @ self.R), np.ascontiguousarray(Rz.T @ self.t), self.f, False, 0.4, 0.3, 2.0, 20)
        xy = Rz[:2, :2] @ p[:2]
        sig = float(math.sqrt(max(cov[0, 0], cov[1, 1])))
        if rms > 2.0 or inl < 0.6 or sig > 0.006 or np.linalg.norm(xy - prior) > 0.03:
            return None
        return xy, max(sig, 0.0008)

    def _rot(self, P, c):
        a, s = math.cos(self.bin_yaw), math.sin(self.bin_yaw)
        return (P - c) @ np.array([[a, s], [-s, a]]) + c

    # ---- one picture
    def look(self, rgb: np.ndarray, q: np.ndarray, bins: np.ndarray, cubes: np.ndarray | None = None, yaws=None, bin_yaw: float = 0.0,
             jaw_cmd: float = 0.0, held: int = -1) -> WristObs:
        """``bins`` (3,2), ``cubes`` (3,3): what is known so far (base frame) - used as starting points and for heights."""
        self.bin_yaw = bin_yaw
        self.set_pose(q)
        self.bins_world = np.asarray(bins, float)[:, :2].copy()
        self.held_mask = None
        if cubes is not None:
            self.last_cube_world = np.asarray(cubes, float).copy()
            self.last_yaw = np.asarray(yaws, float).copy() if yaws is not None else np.zeros(3)
        lab = self.labels(rgb)
        if not getattr(self, "_wb_done", False):
            self._white_ref(rgb)
            lab = self.labels(rgb)
        held_p, hm = self._held(lab, q[5])
        if self.net is not None and held_p.max() > 0.3:          # the geometry already excludes an empty gripper
            held_p = np.asarray(self.net(rgb)["held"][1:], float)
        W = WristObs(np.zeros(3, bool), np.full((3, 3), np.nan), np.zeros(3), np.full(3, np.nan), np.full((3, 2), np.nan), held_p,
                     np.full((3, 2), np.nan), np.full(3, np.nan), dz=self.dz)
        h = held if held >= 0 else int(np.argmax(held_p)) if held_p.max() > 0.6 and (jaw_cmd < 0 or (held_p.max() > 0.8 and self.g[2] > 0.045)) else -1
        hc = None
        if h >= 0:
            self.held_mask = cv2.dilate(hm, np.ones((7, 7), np.uint8)) if hm is not None else None
            hc = self.held_cube(lab, h)
        for j in range(3):
            b = self._bin(lab, j, self.bins_world[j])
            if b is not None:
                W.bin_xy[j], W.bin_sigma[j] = b
                self.bins_world[j] = b[0]
        self._cubes(lab, W, skip=h)
        if hc is not None:
            W.visible[h], W.pos[h], W.yaw[h], W.sigma[h] = True, np.r_[hc[0], self.g[2] + self.dz + HELD_LOCAL[2]], hc[1], 0.001
        for i in np.flatnonzero(W.visible):
            W.offset[i] = ((W.pos[i] - self.g) @ self.Rg)[:2]
        if h >= 0:
            W.extra["held_pos"] = self.g + self.Rg @ HELD_LOCAL if hc is None else np.r_[hc[0], self.g[2] + HELD_LOCAL[2]]
            xy = hc[0] if hc is not None else (self.g + self.Rg @ HELD_LOCAL)[:2]
            yaw = hc[1] if hc is not None else math.atan2(self.Rg[1, 0], self.Rg[0, 0])
            a = self._rot2(self.bins_world), self._rot2(xy[None])[0]
            W.rim, W.clear_mm, W.target = landing(a[1], yaw - self.bin_yaw, a[0])
            W.clear_mm *= 1000
        W.extra.update(held_idx=h, held_seen=hc is not None)
        return W

    def outlines(self, W: WristObs) -> list[dict]:
        """Fitted cubes and bins of the last picture as polygons in relative picture coordinates (for the app)."""
        out, s = [], np.array([self.cam["w"], self.cam["h"]], float)
        add = lambda kind, i, hull: hull is not None and out.append(dict(kind=kind, id=int(i), uv=np.round(hull.reshape(-1, 2) / s, 4).tolist()))
        for j in np.flatnonzero(np.isfinite(W.bin_xy).all(1)):
            c = W.bin_xy[j]
            P = np.r_[self._quad(c, BIN_HALF, BIN_H)]
            if (self._depth(P) > 0.02).all():
                add("bin", j, self.project(P))
        for i in np.flatnonzero(W.visible):
            add("held" if i == W.extra.get("held_idx", -1) else "cube", i,
                self._poly(self._box(W.pos[i], W.yaw[i], W.pos[i][2] - CUBE_HALF, CUBE_HALF, 2 * CUBE_HALF)))
        return out

    def axis_uv(self) -> list:
        """Grasp point and the points 30 mm to either side of it along the jaw, in relative picture coordinates."""
        P = np.array([[0, 0, 0], [-0.03, 0, 0], [0.03, 0, 0]]) + HELD_LOCAL
        return np.round(self.project(P @ self.Rg.T + self.g + [0, 0, self.dz]) / [self.cam["w"], self.cam["h"]], 4).tolist()

    def _rot2(self, P):
        """Base frame -> axes parallel to the bin walls."""
        a, s = math.cos(self.bin_yaw), math.sin(self.bin_yaw)
        return np.asarray(P, float) @ np.array([[a, -s], [s, a]])

    def _white_ref(self, rgb) -> None:
        """Grey floors of the bins in view are the white reference of this camera."""
        ok = []
        for j in range(3):
            b = self._box(self.bins_world[j], 0.0, BIN_FLOOR, 0.026, 0.001)
            uv = self.project(b)
            ok.append((self._depth(b) > 0.03).all() and (uv > 2).all() and (uv[:, 0] < self.cam["w"] - 3).all()
                      and (uv[:, 1] < self.cam["h"] - 3).all() and not self._near_arm(uv).any())
        if any(ok):
            self._white_balance(rgb, self.bins_world[np.array(ok)])
            self._wb_done = True

    def _wall_mask(self, j: int, shape) -> np.ndarray:
        """Walls of bin j in this picture (the camera moves: nothing is cached)."""
        m, o1, o2 = (np.zeros(shape, np.uint8) for _ in range(3))
        c = self.bins_world[j]
        sq = lambda h, z: self._quad(c, h, z)
        out = np.r_[sq(BIN_HALF + 0.0007, 0.0), sq(BIN_HALF + 0.0007, BIN_H)]
        if (self._depth(out) < 0.02).any():
            return m
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(self.project(out) * 16).astype(np.int32)), 1, shift=4)
        cv2.fillConvexPoly(o1, np.round(self.project(sq(0.0395, BIN_FLOOR)) * 16).astype(np.int32), 1, shift=4)
        cv2.fillConvexPoly(o2, np.round(self.project(sq(0.0395, BIN_H)) * 16).astype(np.int32), 1, shift=4)
        return m & (1 - (o1 & o2))

    def _quad(self, c, h, z) -> np.ndarray:
        P = np.array([[c[0] + a * h, c[1] + b * h] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        return np.c_[self._rot(P, c), np.full(4, z)]

    def _height(self, xy) -> tuple[float, bool]:
        keep = self.bins_world
        self.bins_world = self._rot2(keep)
        try:
            return super()._height(self._rot2(np.asarray(xy)[None, :2])[0])
        finally:
            self.bins_world = keep

    def _cubes(self, lab, W: WristObs, skip: int = -1) -> None:
        kern = np.ones((3, 3), np.uint8)
        for i in range(3):
            if i == skip:
                continue
            m = ((lab >> i) & 1).astype(np.uint8)
            if not m.any():
                continue
            block = self._wall_mask(i, m.shape)
            m &= 1 - block
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
            block = cv2.dilate(block, kern)
            best = None
            for b in self._blobs_px(m, 40)[:4]:
                f = self._fit_cube(i, b, block, lab & (7 - (1 << i)))
                if f is not None and (best is None or f["cost"] < best["cost"]):
                    best = f
                    if f["share"] > 0.8 and f["fill"] > 0.8 and not f["partial"]:
                        break                                  # a whole cube: the other patches are reflections or walls
            if best is None or best["share"] < 0.45 or best["fill"] < 0.35:
                continue
            r = float(np.linalg.norm(best["pos"] - self.t))
            W.visible[i], W.pos[i], W.yaw[i] = True, best["pos"], best["yaw"]
            W.sigma[i] = max(best["sigma"], 0.0008) * (1 + (r / 0.25) ** 2) + (0.002 if best["partial"] else 0.0)
            self.last_fit[i] = best
