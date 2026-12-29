"""v4 overhead perception from colour pictures only (what the real webcam delivers).

Every object is a known box standing on a known plane, so its position follows from its outline alone:
  1. colour labelling in white-balanced chromaticity space (grey bin floors are the white reference, measured once per
     episode), one compiled pass;
  2. the arm's own pixels are predicted by forward kinematics and everything that touches them is not used as an edge;
  3. the outline of each blob is fitted by the projected silhouette of the known object (:mod:`visor.perception.geomfit`),
     lens distortion included; height is known from where the object is (table / bin floor / across a rim / gripper);
  4. the fit's covariance says how well the visible part determines the cube (``extra['sigma_mm']``).
Memory, held-cube logic and output are those of :class:`~visor.perception.state_estimator.StateEstimator`.
With ``perception.depth: true`` (debugging) the v3 depth pipeline runs instead.
"""
from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np

from visor.cameras import distort_points, undistort_points
from visor.perception.geomfit import RULES, fit_box, label, label_surface, near_hull
from visor.perception.state_estimator import CUBE_HALF, StateEstimator

BIN_HALF, BIN_H, BIN_FLOOR = 0.044, 0.030, 0.002
WALL_LO, WALL_HI = 0.0295, 0.0565      # |cube centre - bin centre| (max norm) for which the cube overlaps a wall
RIM_Z0 = 0.030                         # a cube left on a rim lies flat across the wall (20 of 20 settled that way in the twin)


CUBE_RED = 0.11      # real table: a red cube has 0.20-0.29, wood in shadow 0.04-0.06


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(3, thread_name_prefix="cubes")
    return _POOL


def surface_reference(rgb: np.ndarray) -> np.ndarray:
    """Colour of the bare table around every pixel (H,W,3; green = 1): wood colour times the light falling there.
    Coloured objects, bin floors and dark things do not count. Follows glare and the webcam's own colour changes."""
    s = cv2.resize(rgb, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32) + 1
    c, bright, out = np.log(s), s.max(-1) > 40, []
    for a in (c[..., 0] - c[..., 1], c[..., 2] - c[..., 1]):
        mid = float(np.median(a[bright])) if bright.any() else 0.0
        w = ((np.abs(a - mid) < 0.45) & bright).astype(np.float32)
        b = np.full_like(a, mid)
        for _ in range(3):
            n = cv2.GaussianBlur(w, (0, 0), 14)
            b = np.where(n > 0.02, cv2.GaussianBlur(a * w, (0, 0), 14) / np.maximum(n, 1e-6), mid).astype(np.float32)
            w = w * (np.abs(a - b) < 0.16)
        out.append(b)
    r = np.exp(np.dstack([out[0], np.zeros_like(out[0]), out[1]]))
    return cv2.resize(r, (rgb.shape[1], rgb.shape[0]))


class ArmMask:
    """Projects the arm (convex hulls of its parts, posed by forward kinematics) into a camera picture."""

    _cache: dict = {}

    def __init__(self, ik, max_pts: int = 40, opposite: bool = False):
        self.m = ik.m                                     # kinematic model (no meshes) at the base frame's origin
        self.d = mujoco.MjData(self.m)
        from visor.robot_spec import SPEC
        key = (SPEC.name, opposite)
        if key not in ArmMask._cache:
            ArmMask._cache[key] = self._hulls(SPEC, max_pts, opposite)
        self.parts = [(self.m.body(n).id, V) for n, V in ArmMask._cache[key]]

    @staticmethod
    def _hulls(spec, max_pts: int, opposite: bool = False) -> list:
        """(body name, hull points in the body frame) of every visible part, from the full model. ``opposite``: the wrist
        camera and its mount on the other face of the gripper (mirrored as in ``Scene.set_camera_side``)."""
        m = mujoco.MjModel.from_xml_path(str(spec.scene_xml))
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        jaw = m.body(spec.fixed_jaw_body).id
        mount = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "wrist_cam_mount_32x32_so101")
        out = []
        for n in spec.arm_bodies:
            b = m.body(n).id
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != b or m.geom_group[g] == 3:
                    continue
                s = m.geom_size[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    k = m.geom_dataid[g]
                    V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    # extreme points along evenly spread directions: a compact stand-in for the convex hull
                    i = np.arange(max_pts) + 0.5
                    ph, th = np.arccos(1 - 2 * i / max_pts), np.pi * (1 + 5 ** 0.5) * i
                    U = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
                    V = V[np.unique(np.argmax(V @ U.T, axis=0))]
                else:
                    e = s if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else \
                        np.array([s[0], s[0], s[0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else s[1]])
                    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * e
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                P = V.astype(float) @ R.reshape(3, 3).T + m.geom_pos[g]
                if opposite and (n in ("wrist_camera_mount", "wrist_camera") or
                                 (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] == mount)):
                    w = P @ d.xmat[b].reshape(3, 3).T + d.xpos[b]              # -> gripper frame, mirrored there
                    P = (w - d.xpos[jaw]) @ d.xmat[jaw].reshape(3, 3) * [1.0, -1.0, 1.0]
                    out.append((spec.fixed_jaw_body, P))
                    continue
                out.append((n, P))
        return out

    def points(self, q: np.ndarray) -> list[np.ndarray]:
        """Hull points of every part in the robot base frame."""
        self.d.qpos[:6] = np.asarray(q, float)[:6]
        mujoco.mj_kinematics(self.m, self.d)
        return [V @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b] for b, V in self.parts]


class RGBEstimator(StateEstimator):
    MIN_EDGE = 12                                        # outline pixels needed for a fit that ignores blocked edges
    SCALE = 4                                            # the arm mask is drawn at a quarter of the picture size

    def __init__(self, cam: dict, base_pose=(0.0, 0.22, 0.0), ik=None, colors: dict | None = None):
        super().__init__(cam, base_pose)
        self.colors = colors
        self.R, self.t = np.ascontiguousarray(cam["R"], float), np.ascontiguousarray(cam["pos"], float)
        self.f = float(cam["fx"])
        self.off = float(cam.get("px_offset", 0.5))
        self.wb = np.ones(3)
        self.min_v = 14.0
        # real table (calib/surface.yaml, see load_camera): colours are judged against the wood around them, bins may be
        # turned and have their measured size. None (simulation): grey bin floors are the reference, bins are square.
        self.surface = cam.get("surface")
        self.bin_half = float((self.surface or {}).get("bin_half", BIN_HALF))
        self.bin_yaw = np.zeros(3)
        self.bias = np.array([0.5, 0.5, 0.5])            # px the true edge lies outside the mask, per colour (learned)
        self.arm = ArmMask(ik, opposite=bool((cam.get("surface") or {}).get("camera_opposite"))) if ik is not None else None
        self.arm_small: np.ndarray | None = None
        self.joints: np.ndarray | None = None
        self.sigma = np.full(3, 0.004)                   # m, of the latest position of every cube
        self.on_rim = np.zeros(3, bool)
        self.bin_cover = np.zeros(3)
        self._key = None
        self.last_fit: dict = {}

    def set_camera(self, cam: dict) -> None:
        """The camera was moved and measured again; everything known about the table stays."""
        self.cam = dict(cam)
        self.R, self.t = np.ascontiguousarray(cam["R"], float), np.ascontiguousarray(cam["pos"], float)
        self._key = self._fat_key = None
        self.update_arm(self.joints)

    # ------------------------------------------------------------------ picture -> labels
    def labels(self, rgb: np.ndarray) -> np.ndarray:
        if self._key is not rgb:
            if self.surface:
                self.lab = self._labels_on_surface(rgb)
            else:
                self.lab = np.empty(rgb.shape[:2], np.uint8)
                label(np.ascontiguousarray(rgb), self.wb, RULES, self.min_v, self.lab)
            self._key = rgb
        return self.lab

    def roi_mask(self, h: int, w: int) -> np.ndarray | None:
        """Part of a (h, w) picture that matters: ``cam["roi"]`` is a polygon on the table (m), so it follows a moved camera."""
        if self.cam.get("roi") is None:
            return None
        key = (h, w, self.t.tobytes(), self.R.tobytes(), np.asarray(self.cam["roi"]).tobytes())
        if getattr(self, "_roi_key", None) != key:
            P = np.asarray(self.cam["roi"], float)
            uv = (self.project(np.c_[P, np.zeros(len(P))]) + 0.5) * [w / self.cam["w"], h / self.cam["h"]] - 0.5
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
            self._roi, self._roi_key = m > 0, key
        return self._roi

    def _labels_on_surface(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        roi = self.roi_mask(h, w)                         # nothing outside the crop is ever a cube or a bin
        lab, self.pale_green, self.pale_blue, self.bin_red, self.true_red = label_surface(
            cv2.blur(rgb, (3, 3)), surface_reference(rgb), rgb, np.asarray(self.surface["margin"], np.float32), np.float32(CUBE_RED),
            np.ones((h, w), bool) if roi is None else roi)
        return lab

    def _labels_on_surface_plain(self, rgb: np.ndarray) -> np.ndarray:
        """The same in numpy (10 times slower): what tests/test_live_feed.py compares :func:`label_surface` with."""
        n = cv2.blur(rgb, (3, 3)).astype(np.float32) / surface_reference(rgb)
        n /= n.sum(-1, keepdims=True) + 1e-6
        r, g, b = n[..., 0], n[..., 1], n[..., 2]
        lim, lit = self.surface["margin"], rgb.max(-1) > 40
        lab = ((np.minimum(r - g, r - b) > lim[0]) & lit).astype(np.uint8)
        lab |= ((np.minimum(g - r, g - b) > lim[1]) & lit).astype(np.uint8) << 1
        lab |= ((np.minimum(b - r, b - g) > lim[2]) & lit).astype(np.uint8) << 2
        # an overexposed green cube looks cyan (green = blue); a pale blue one keeps more blue than green
        self.pale_green = ((g - r > 0.08) & (b - g < 0.03) & (b - g > -0.05) & (rgb[..., 1] > 150)).astype(np.uint8)
        self.pale_blue = ((b - r > 0.15) & (b - g > 0.01) & lit).astype(np.uint8) & (1 - self.pale_green)       # see _washed_out
        self.bin_red = (np.minimum(r - g, r - b) > 0.08).astype(np.uint8)
        self.true_red = (np.minimum(r - g, r - b) > CUBE_RED).astype(np.uint8)
        roi = self.roi_mask(*rgb.shape[:2])
        if roi is not None:                               # nothing outside the crop is ever a cube or a bin
            lab[~roi] = 0
            self.pale_blue[~roi] = 0
            self.pale_green[~roi] = 0
        return lab

    def project(self, pw: np.ndarray) -> np.ndarray:
        """World points -> pixels of the real (distorted) picture."""
        pc = (np.asarray(pw, float) - self.t) @ self.R
        u = self.f * pc[..., 0] / -pc[..., 2] + self.cam["cx"] - self.off
        v = -self.f * pc[..., 1] / -pc[..., 2] + self.cam["cy"] - self.off
        return distort_points(np.stack([u, v], -1), self.cam)

    def ideal(self, uv: np.ndarray) -> np.ndarray:
        """Pixels -> undistorted coordinates relative to the principal point."""
        return undistort_points(uv, self.cam) - [self.cam["cx"] - self.off, self.cam["cy"] - self.off]

    def ray_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        p = self.ideal(np.atleast_2d(uv))
        d = np.c_[p[:, 0] / self.f, -p[:, 1] / self.f, -np.ones(len(p))] @ self.R.T
        return self.t + ((z - self.t[2]) / d[:, 2])[:, None] * d

    def update_arm(self, joints) -> None:
        """Draw the mask of the arm for the current joint angles."""
        if self.arm is None or joints is None:
            return
        self.joints = np.asarray(joints, float)
        h, w = self.cam["h"] // self.SCALE, self.cam["w"] // self.SCALE
        m = np.zeros((h, w), np.uint8)
        for P in self.arm.points(self.joints):
            uv = self.project(self.base_to_world(P)) / self.SCALE
            if np.isfinite(uv).all():
                cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        self.arm_small = m

    def _near_arm(self, uv: np.ndarray) -> np.ndarray:
        """Is each pixel on (or within ~4 px of) the predicted arm?"""
        if self.arm_small is None:
            return np.zeros(len(uv), bool)
        h, w = self.arm_small.shape
        x = np.clip((uv[:, 0] / self.SCALE).round().astype(int), 0, w - 1)
        y = np.clip((uv[:, 1] / self.SCALE).round().astype(int), 0, h - 1)
        return self._arm_fat()[y, x] > 0

    def _arm_fat(self):
        if getattr(self, "_fat_key", None) is not self.arm_small:
            self._fat, self._fat_key = cv2.dilate(self.arm_small, np.ones((3, 3), np.uint8)), self.arm_small
        return self._fat

    def hidden(self, pw: np.ndarray) -> bool:
        """Does the arm hide this world point from the camera?"""
        return bool(self._near_arm(self.project(pw)[None])[0])

    # ------------------------------------------------------------------ outlines
    def _blobs_px(self, mask: np.ndarray, min_px: int):
        """(x, y, w, h, area, label image, id) of connected components, largest first."""
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ks = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_px]
        ks.sort(key=lambda k: -st[k, cv2.CC_STAT_AREA])
        return [(*st[k], lab, k) for k in ks]

    @staticmethod
    def _outline(b) -> np.ndarray:
        """Outer outline pixels (N,2) of one component."""
        x, y, w, h, _, lab, k = b
        roi = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        c, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(c, key=len).reshape(-1, 2).astype(float) + [x, y]

    def _valid(self, uv: np.ndarray, block: np.ndarray | None = None) -> np.ndarray:
        """Outline points that are true object edges: not at the picture border, not at the arm, not at ``block``."""
        ok = (uv[:, 0] > 1) & (uv[:, 1] > 1) & (uv[:, 0] < self.cam["w"] - 2) & (uv[:, 1] < self.cam["h"] - 2)
        ok &= ~self._near_arm(uv)
        if block is not None:
            x, y = uv[:, 0].astype(int), uv[:, 1].astype(int)
            ok &= block[y, x] == 0
        return ok

    # ------------------------------------------------------------------ bins
    def detect_bins(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> np.ndarray | None:
        if depth is not None:
            return super().detect_bins(rgb, depth)
        first = self.bins_world is None and not hasattr(self, "_wb_done")
        out = self._fit_bins(self.labels(rgb))
        if first and np.isfinite(out).any() and not self.surface:
            self._white_balance(rgb, out)                 # the grey bin floors are the white reference of the episode
            self._wb_done = True
            out = self._fit_bins(self.labels(rgb))
        self.bin_xy_new = out.copy()
        if np.isnan(out).any():
            return None
        self.bins_world = out
        self.bin_px = self.bin_px_new.copy()
        return out

    def _fit_bins(self, lab) -> np.ndarray:
        out = np.full((3, 2), np.nan)
        self.bin_px_new, self.bin_cover = np.zeros(3), np.zeros(3)
        half, turned = self.bin_half, bool(self.surface)
        side = 2 * half * self.f / self.t[2]
        for j in range(3):
            m = ((lab >> j) & 1).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            best = None
            blobs = self._blobs_px(m, 60)[:4]
            if j == 2 and turned:                         # washed-out blue walls; the floor may count too: only the outside is used
                blobs += self._blobs_px(cv2.morphologyEx(m | self.pale_blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 60)[:4]
            if j == 0 and turned:                         # without the reddish shaded wood next to the wall
                blobs += self._blobs_px(cv2.morphologyEx(m & self.bin_red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 60)[:4]
            for b in blobs:
                if max(b[2], b[3]) < 0.6 * side:
                    continue
                uv = self._outline(b)
                hull = cv2.convexHull(uv.astype(np.float32))          # a cube across the rim opens the ring: keep outer edges
                uv = uv[near_hull(uv, hull.reshape(-1, 2).astype(np.float64), 2.5)]
                uv = uv[self._valid(uv)]
                if len(uv) < 60:
                    continue
                c = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
                if max(b[2], b[3]) < 0.9 * side and self.bins_world is not None:
                    x0 = np.r_[self.bins_world[j], self.bin_yaw[j], 0.5]
                else:
                    x0 = np.r_[self.ray_plane(c, BIN_H)[0][:2], 0, 0.5]
                p, rms, cov, inl = fit_box(np.ascontiguousarray(self.ideal(uv)), x0, 0.0, half, BIN_H, self.R, self.t,
                                           self.f, turned, 0.5, 0.4, 3.0, 25)
                for turn in (math.pi / 4, math.pi / 8, -math.pi / 8) if turned else ():      # lying askew: the fit has to start near its angle
                    if inl >= 0.85 and rms <= 1.2:
                        break
                    alt = fit_box(np.ascontiguousarray(self.ideal(uv)), np.r_[self.ray_plane(c, BIN_H)[0][:2], turn, 0.5], 0.0, half,
                                  BIN_H, self.R, self.t, self.f, turned, 0.5, 0.4, 3.0, 25)
                    if (alt[3], -alt[1]) > (inl, -rms):
                        p, rms, cov, inl = alt
                if turned and any(np.linalg.norm(p[:2] - out[k]) < 1.5 * half for k in range(j) if np.isfinite(out[k]).all()):
                    continue                              # the dark floor of another bin
                cover = inl * len(uv) / (4.1 * side)
                if inl > 0.55 and rms < 2.2 and cover > 0.3 and (best is None or cover > best[0]):
                    best = (cover, p)
            if best is not None:
                out[j] = best[1][:2]
                self.bin_yaw[j] = (best[1][2] + math.pi / 4) % (math.pi / 2) - math.pi / 4 if turned else 0.0
                self.bin_cover[j] = best[0]
                self.bin_px_new[j] = best[0] * 1000
        return out

    def _white_balance(self, rgb, bins) -> None:
        px = []
        for c in bins[np.isfinite(bins).all(1)]:
            g = np.stack(np.meshgrid(np.linspace(-0.026, 0.026, 12), np.linspace(-0.026, 0.026, 12)), -1).reshape(-1, 2)
            uv = np.round(self.project(np.c_[g + c, np.full(len(g), BIN_FLOOR)])).astype(int)
            uv = uv[(uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < rgb.shape[1]) & (uv[:, 1] < rgb.shape[0])]
            v = rgb[uv[:, 1], uv[:, 0]].astype(float)
            s = v.max(1) - v.min(1)
            px.append(v[(s < 0.45 * v.max(1) + 4) & (v.max(1) > 18)])      # a cube lying in the bin is not grey
        px = np.concatenate(px) if px else np.zeros((0, 3))
        if len(px) < 60:
            return
        m = np.median(px, 0)
        wb = np.clip(m.mean() / np.maximum(m, 1), 0.6, 1.7)
        self.wb = wb / wb.max()
        self.min_v = float(np.clip(0.16 * m.mean(), 8, 22))
        self._key = None

    def track_bins(self, rgb, depth, min_shift: float = 0.006, max_shift: float = 0.10, min_frac: float = 0.72) -> list[int]:
        if depth is not None:
            return super().track_bins(rgb, depth)
        if self.bins_world is None:
            return []
        new, moved = self._fit_bins(self.labels(rgb)), []
        for j in range(3):
            if not np.isfinite(new[j]).all() or self.bin_cover[j] < min_frac:
                continue
            if min_shift < float(np.linalg.norm(new[j] - self.bins_world[j])) < max_shift:
                self.bins_world[j] = new[j]
                moved.append(j)
        return moved

    def _wall_mask(self, j: int, shape) -> np.ndarray:
        """Pixels of the walls of bin ``j`` (a cube of the same colour must not merge with them)."""
        key = (j, self.bins_world[j].tobytes(), self.bin_yaw[j])
        C = self.__dict__.setdefault("_walls", {})
        if C.get(j, (None,))[0] != key:
            m, o = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
            c = self.bins_world[j]
            cs, sn, H = math.cos(self.bin_yaw[j]), math.sin(self.bin_yaw[j]), self.bin_half
            sq = lambda h, z: self.project(np.array([[c[0] + (cs * a - sn * b) * h, c[1] + (sn * a + cs * b) * h, z] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]))
            outer = np.r_[sq(H + 0.0005, 0.0), sq(H + 0.0005, BIN_H)]
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(outer * 16).astype(np.int32)), 1, shift=4)
            # the opening: the floor rectangle seen through the top rectangle
            for z, e in ((BIN_FLOOR, H - 0.004), (BIN_H, H - 0.004)):
                o[:] = 0
                cv2.fillConvexPoly(o, np.round(sq(e, z) * 16).astype(np.int32), 1, shift=4)
                inner = o if z == BIN_FLOOR else inner & o
                o = o.copy()
            m &= 1 - inner
            C[j] = (key, m)
        return C[j][1]

    # ------------------------------------------------------------------ cubes
    def detect_cubes(self, rgb: np.ndarray, depth: np.ndarray | None = None, P=None):
        if depth is not None:
            return super().detect_cubes(rgb, depth, P)
        lab = self.labels(rgb)
        pos, yaw, vis = np.full((3, 3), np.nan), np.zeros(3), np.zeros(3, bool)
        self.last_partial = np.zeros(3, bool)
        self.last_top_xy = [None, None, None]
        self.new_sigma = np.full(3, np.nan)
        self.last_fit = {}
        self.on_rim_new = np.zeros(3, bool)
        if self.surface:                                  # real pictures: more to filter and fit, one thread per colour
            for f in [_pool().submit(self._detect_cube, i, lab, pos, yaw, vis) for i in range(3)]:
                f.result()
        else:
            for i in range(3):
                self._detect_cube(i, lab, pos, yaw, vis)
        return pos, yaw, vis

    def _detect_cube(self, i: int, lab, pos, yaw, vis) -> None:
        """Cube ``i`` in the label picture; writes only entries ``i`` of the results and of the estimator."""
        m = ((lab >> i) & 1).astype(np.uint8)
        if i == 0 and self.surface:
            m &= self.true_red                        # brown wood in the arm's shadow looks a little red
        if i >= 1 and self.surface:
            m = self._washed_out(m, green=i == 1)
        block, raw = None, None
        if self.bins_world is not None:
            block = self._wall_mask(i, m.shape)
            m = m & (1 - block)
            if self.surface:                          # worn or shiny paint: a cube seen in patches is one cube
                raw = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) & (1 - block)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            block = cv2.dilate(block, np.ones((3, 3), np.uint8))
        best, others = None, lab & (7 - (1 << i))
        for b in self._blobs_px(m, 25)[:4] + (self._blobs_px(raw, 25)[:4] if raw is not None else []):
            f = self._fit_cube(i, b, block, others)
            if f is not None and self.surface and (f["fill"] < 0.25 or not self._on_table(f["pos"])):
                continue                              # slivers of a bin wall, cables, the arm's own parts
            if f is not None and self.surface and np.isfinite(self.last_cube_world[i]).all() and f["fill"] < 0.45:
                continue                              # known cube: a scrap of colour does not move it, a proper view does
            if f is not None and self.surface and f["share"] < 0.2 and f["fill"] < 0.5:
                continue                              # a scrap with no edge of its own (all at the arm or a wall): no evidence
            if f is not None and (best is None or f["cost"] < best["cost"]):
                best = f
        if best is None:
            return
        self.last_fit[i] = best
        pos[i] = best["pos"]
        yaw[i] = ((best["yaw"] + math.pi / 4) % (math.pi / 2)) - math.pi / 4
        vis[i] = True
        self.last_partial[i] = best["partial"]
        self.on_rim_new[i] = best["rim"]
        self.new_sigma[i] = best["sigma"]
        self.last_top_xy[i] = best["top"]

    def _washed_out(self, strong: np.ndarray, green: bool = False) -> np.ndarray:
        """Blue pixels plus the overexposed top of a blue cube: pale patches count where they have the size of a cube and
        lie outside the bins and off the arm (grey bin floors and the white arm look pale blue too)."""
        m = (self.pale_green if green else self.pale_blue).copy()
        for c in self.bins_world if self.bins_world is not None and not green else ():      # bin floors are too dark for "pale green"
            if np.isfinite(c).all() and np.abs(c).max() < 1.0:
                h = self.bin_half + 0.006
                q = np.array([[c[0] + a * h, c[1] + b * h, z] for z in (0.0, BIN_H) for a in (-1, 1) for b in (-1, 1)])
                cv2.fillConvexPoly(m, cv2.convexHull(np.round(self.project(q)).astype(np.int32)), 0)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | strong
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        s, area = self._side(0.0, 0.0), st[:, cv2.CC_STAT_AREA]
        keep = (area > 0.4 * s * s) & (area < 2.0 * s * s) & (np.maximum(st[:, 2], st[:, 3]) < 2.0 * s)
        keep[0] = False
        if not keep.any():
            return strong
        if self.arm_small is not None:
            arm = cv2.resize(self.arm_small, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if green:                                     # shaded parts of the white arm have this colour: keep well away
                arm = cv2.dilate(arm.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            keep &= np.bincount(lab[arm], minlength=n) < 0.1 * area
        return strong | keep[lab].astype(np.uint8)

    def _on_table(self, p) -> bool:
        """Inside the arm's work area (config safety.workspace, SO-101 reach)."""
        return abs(p[0]) < 0.30 and 0.10 < math.hypot(p[0] - self.base[0], p[1] - self.base[1]) < 0.43

    def _height(self, xy) -> tuple[float, bool]:
        """Height of the lowest point of a cube at ``xy`` (table, bin floor or leaning across a wall) and "on a rim"."""
        if self.bins_world is None:
            return 0.0, False
        d = np.max(np.abs(self.bins_world - xy), axis=1).min()
        return (0.002, False) if d < WALL_LO else (RIM_Z0, True) if d < WALL_HI - 0.004 else (0.0, False)

    def _side(self, x: float, y: float) -> float:
        """Edge length (px) of a cube seen around pixel (x, y)."""
        return 2 * CUBE_HALF * self.f / self.t[2]

    def _fit_cube(self, i: int, b, block, others=None) -> dict | None:
        x, y, w, h, area, _, _ = b
        side = self._side(x + w / 2, y + h / 2)
        if max(w, h) > 2.6 * side or area > 3.2 * side * side:
            return None                                   # a bin that is not known yet
        uv0 = self._outline(b)
        ok = self._valid(uv0, block)
        if others is not None:                            # where another coloured object touches, the edge may be its edge
            x0, y0 = max(0, x - 4), max(0, y - 4)
            o = cv2.dilate((others[y0:y + h + 4, x0:x + w + 4] > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
            ok2 = ok & (o[(uv0[:, 1] - y0).astype(int), (uv0[:, 0] - x0).astype(int)] == 0)
            if ok2.sum() > 0.4 * len(uv0):
                ok = ok2
        uv = uv0[ok] if ok.sum() >= self.MIN_EDGE else uv0
        pts = np.ascontiguousarray(self.ideal(uv))
        c = self.ray_plane(np.array([x + (w - 1) / 2, y + (h - 1) / 2]), CUBE_HALF)[0][:2]
        mem = self.last_cube_world[i]
        share = float(ok.mean())
        starts = [c]
        if share < 0.8 and np.isfinite(mem).all() and np.linalg.norm(mem[:2] - c) < 0.035:
            starts.append(mem[:2])
        best = None
        for xy0 in starts:
            z0, rim = self._height(xy0)
            for y0 in (0.0, math.pi / 4) if not (np.isfinite(mem).all() and len(starts) > 1) else (self.last_yaw[i],):
                p, rms, cov, inl = fit_box(pts, np.r_[xy0, y0, self.bias[i]], z0, CUBE_HALF, 2 * CUBE_HALF, self.R, self.t, self.f,
                                           True, self.bias[i], 0.25, 2.5, 20)
                z1, rim1 = self._height(p[:2])
                if z1 != z0 and rms < 1e2:                # the fit moved it to another support: use that height
                    z0, rim = z1, rim1
                    p, rms, cov, inl = fit_box(pts, p, z0, CUBE_HALF, 2 * CUBE_HALF, self.R, self.t, self.f, True, self.bias[i],
                                               0.25, 2.5, 12)
                if best is None or rms < best[1]:
                    best = (p, rms, cov, inl, z0, rim)
        p, rms, cov, inl, z0, rim = best
        if rms > 1e2:
            return None
        sig = float(math.sqrt(max(cov[0, 0], cov[1, 1])))
        corners = self._area(p, z0)
        fill = area / max(corners, 1.0)                   # visible share of the silhouette
        rim_tilt = rim and rms > 1.0
        if fill < 0.12 or (inl < 0.5 and not rim) or (rms > 1.9 and not rim_tilt and share > 0.8 and fill < 0.6):
            return None
        sig = min(0.05, max(sig, 0.0006) * (1.0 + (2.0 if rim else 0.0)) + (0.004 if rim_tilt else 0.0))
        partial = bool(fill < 0.55 or sig > 0.004)
        jump = float(np.linalg.norm(p[:2] - mem[:2])) if np.isfinite(mem).all() and self.last_held != i else 0.0
        if jump > 0.06 and (fill < 0.7 or inl < 0.75):
            return None                                   # a resting cube does not jump: weak evidence far from memory
        if not partial and share > 0.95 and not rim and rms < 0.8:
            self.bias[i] += 0.1 * (np.clip(p[3], 0.0, 1.2) - self.bias[i])
        step = max(1, len(uv0) // 40)
        top = self.ray_plane(uv0[::step], z0 + 2 * CUBE_HALF)[:, :2]
        return dict(pos=np.r_[p[:2], z0 + CUBE_HALF], yaw=float(p[2]), rms=float(rms), sigma=sig, fill=float(fill), share=share, rim=rim,
                    partial=partial, top=top, cost=float(rms + 2 * (1 - min(fill, 1.0)) + 20 * max(0.0, jump - 0.03)), z0=z0)

    def _area(self, p, z0) -> float:
        cs, sn = math.cos(p[2]), math.sin(p[2])
        c = [[p[0] + cs * a - sn * b, p[1] + sn * a + cs * b, z] for z in (z0, z0 + 2 * CUBE_HALF)
             for a, b in ((CUBE_HALF, CUBE_HALF), (CUBE_HALF, -CUBE_HALF), (-CUBE_HALF, -CUBE_HALF), (-CUBE_HALF, CUBE_HALF))]
        return float(cv2.contourArea(cv2.convexHull(self.project(np.array(c)).astype(np.float32))))

    # ------------------------------------------------------------------ marker, observation
    def detect_marker(self, rgb: np.ndarray, depth: np.ndarray | None = None, P=None, z_hint: float | None = None):
        if depth is not None:
            return super().detect_marker(rgb, depth, P)
        if z_hint is None:
            return None
        m = ((self.labels(rgb) >> 3) & 1).astype(np.uint8)
        bl = self._blobs_px(m, 20)
        if not bl:
            return None
        x, y, w, h, area, lab, k = bl[0]
        d = 0.020 * self.f / (self.t[2] - z_hint)         # expected diameter (px)
        if x <= 1 or y <= 1 or x + w >= self.cam["w"] - 1 or y + h >= self.cam["h"] - 1 or area < 0.6 * math.pi / 4 * d * d:
            return None                                   # cut off or partly hidden: its centre would be biased
        (cx, cy), _ = cv2.minEnclosingCircle(self._outline(bl[0]).astype(np.float32))
        yy, xx = np.nonzero(lab[y:y + h, x:x + w] == k)
        return self.ray_plane(np.array([xx.mean() + x, yy.mean() + y]), z_hint)[0]

    def observe(self, rgb, depth, joints, jaw_cmd, grasp_pos_base, touch=None, touch_veto: float = 0.6):
        if depth is not None:
            return super().observe(rgb, depth, joints, jaw_cmd, grasp_pos_base, touch, touch_veto)
        self.update_arm(joints)
        prev = self.sigma.copy()
        obs = super().observe(rgb, None, joints, jaw_cmd, grasp_pos_base, touch, touch_veto)
        used = obs.cube_visible & ~self.last_partial & ~obs.held
        grow = np.minimum(prev + 0.0002, 0.02)            # unseen: trust the memory a little less every look
        self.sigma = np.where(obs.held, 0.004, np.where(used, np.nan_to_num(self.new_sigma, nan=0.004), grow))
        self.on_rim = np.where(obs.held, False, np.where(used, self.on_rim_new, self.on_rim))
        obs.extra["sigma_mm"] = (1000 * self.sigma).round(2).tolist()
        obs.extra["on_rim"] = self.on_rim.copy()
        return obs

    def seed_cubes(self, rgb, depth):
        if depth is None and self.joints is None and self.arm is not None:
            from visor.control.primitives import PARK_Q
            self.update_arm(PARK_Q)
        ok = super().seed_cubes(rgb, depth)
        if depth is None:
            self.sigma = np.where(ok, np.nan_to_num(self.new_sigma, nan=0.004), self.sigma)
            self.on_rim = self.on_rim_new.copy()
        return ok

    def reset(self) -> None:
        super().reset()
        self.joints = None
