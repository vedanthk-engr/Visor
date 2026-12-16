"""Camera -> object state.

Pipeline (overhead RGB-D, fixed camera with known intrinsics/extrinsics):
  1. back-project the depth image to a world-frame point cloud (height map);
  2. keep pixels above the table (height > 6 mm), which makes the detector
     independent of table colour / texture;
  3. lighting-normalised colour classification in rg-chromaticity space
     (r = R/(R+G+B) ...) with dominance margins -> robust to intensity changes;
  4. connected components; components larger than 5 cm are bin rims, small
     ones are cubes; the magenta component is the wrist calibration marker;
  5. cube position = centroid of its top-face points, yaw = min-area rectangle;
  6. world -> robot base frame using the (wiggle-calibrated) base pose;
  7. proprioceptive "held" inference: closed jaw command but jaw blocked open
     (something between the fingers) + a cube near the grasp point / occluded.

Bins are static, so they are detected with the arm parked at the start of an
episode and re-used (re-detected when fully visible).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from visor.perception.fast import FrontEnd
from visor.robot_spec import SPEC

COLORS = ["red", "green", "blue"]
CUBE_HALF = 0.0125
PARTIAL_FRAC = 0.55     # visible top-face area / expected area below which a detection counts as partial (occluded)
BIN_INNER_HALF = 0.040
MAX_REST_TOP = 0.062    # m: highest possible top face of a cube that is not in the gripper (rim 30 mm + cube 25 mm + noise)


@dataclass
class Observation:
    """Perceived task state. Positions in the ROBOT BASE frame."""
    joints: np.ndarray                    # (6,) proprioception
    cube_pos: np.ndarray                  # (3,3)
    cube_yaw: np.ndarray                  # (3,)
    cube_visible: np.ndarray              # (3,) bool
    held: np.ndarray                      # (3,) bool
    in_bin: np.ndarray                    # (3,3) bool  cube i inside bin j
    bin_xy: np.ndarray                    # (3,2)
    marker_world: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def sorted_mask(self) -> np.ndarray:
        return np.array([self.in_bin[i, i] for i in range(3)])


def chroma_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    f = rgb.astype(np.float32)
    s = f.sum(-1) + 1e-3
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    bright = f.max(-1) > 22
    return {
        "red": bright & (r > 0.50) & (r - g > 0.22) & (r - b > 0.22),
        "green": bright & (g > 0.45) & (g - r > 0.15) & (g - b > 0.15),
        "blue": bright & (b > 0.45) & (b - r > 0.18) & (b - g > 0.08),
        "magenta": bright & (r > 0.36) & (b > 0.33) & (g < 0.22),
    }


class StateEstimator:
    def __init__(self, cam: dict, base_pose=(0.0, 0.22, 0.0)):
        self.cam = cam
        self.set_base_pose(base_pose)
        h, w = cam["h"], cam["w"]
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        off = float(cam.get("px_offset", 0.5))      # 0.5: MuJoCo/nominal cameras; 0: OpenCV-calibrated cameras
        self._xn = (u - cam["cx"] + off) / cam["fx"]
        self._yn = -(v - cam["cy"] + off) / cam["fy"]
        self.front = FrontEnd(cam, self._xn, self._yn)     # v3: one compiled pass per frame
        self.bins_world: np.ndarray | None = None
        self.last_cube_world = np.full((3, 3), np.nan)
        self.last_yaw = np.zeros(3)
        self.last_held = -1
        self.age = np.zeros(3, int)

    # ------------------------------------------------------------------ frames
    def set_base_pose(self, base_pose) -> None:
        """Base pose (x, y, yaw) in the world frame, e.g. from wiggle self-calibration."""
        self.base = np.asarray(base_pose, float)

    def world_to_base(self, p: np.ndarray) -> np.ndarray:
        bx, by, byaw = self.base
        p = np.asarray(p, float)
        c, s = math.cos(byaw), math.sin(byaw)
        dx, dy = p[..., 0] - bx, p[..., 1] - by
        return np.stack([c * dx + s * dy, -s * dx + c * dy, p[..., 2]], -1)

    def base_to_world(self, p: np.ndarray) -> np.ndarray:
        bx, by, byaw = self.base
        p = np.asarray(p, float)
        c, s = math.cos(byaw), math.sin(byaw)
        return np.stack([bx + c * p[..., 0] - s * p[..., 1], by + s * p[..., 0] + c * p[..., 1], p[..., 2]], -1)

    def backproject(self, depth: np.ndarray) -> np.ndarray:
        """(H,W) metric depth -> (H,W,3) world points."""
        z = depth.astype(np.float64)
        pc = np.stack([self._xn * z, self._yn * z, -z], -1)
        return pc @ self.cam["R"].T + self.cam["pos"]

    def project(self, pw: np.ndarray) -> np.ndarray:
        """World points (...,3) -> pixel coords (...,2)."""
        pc = (np.asarray(pw) - self.cam["pos"]) @ self.cam["R"]
        off = float(self.cam.get("px_offset", 0.5))
        u = self.cam["fx"] * pc[..., 0] / -pc[..., 2] + self.cam["cx"] - off
        v = -self.cam["fy"] * pc[..., 1] / -pc[..., 2] + self.cam["cy"] - off
        return np.stack([u, v], -1)

    # ------------------------------------------------------------------ detection
    def _components(self, mask: np.ndarray, min_px: int = 12):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        return [(lab == k) for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_px]

    @staticmethod
    def _blobs(mask: np.ndarray, P: np.ndarray, min_px: int) -> list[np.ndarray]:
        """World points (n, 3) of every connected component with at least ``min_px`` pixels (v3: bounding-box access)."""
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for k in range(1, n):
            x, y, w, h, area = st[k]
            if area >= min_px:
                s = np.s_[y:y + h, x:x + w]
                out.append(P[s][lab[s] == k])
        return out

    def detect_bins(self, rgb: np.ndarray, depth: np.ndarray) -> np.ndarray | None:
        """Detect the 3 bin rims (world xy). Returns (3,2) or None if any is missing."""
        P, lab, _ = self.front(rgb, depth, self.bins_world)
        hgt = P[..., 2]
        band = (hgt > 0.012) & (hgt < 0.045)
        out = np.full((3, 2), np.nan)
        self.bin_px_new = np.zeros(3)
        for j, c in enumerate(COLORS):
            m = (((lab >> j) & 1).astype(bool) & band).astype(np.uint8)
            best = None
            for pts in self._blobs(m, P, 40):
                xy = pts[:, :2]
                ext = xy.max(0) - xy.min(0)
                if ext.max() > 0.06:  # ring-sized
                    if best is None or len(xy) > best[0]:
                        rect = cv2.minAreaRect(xy.astype(np.float32))
                        best = (len(xy), np.array(rect[0]))
            if best is not None:
                out[j] = best[1]
                self.bin_px_new[j] = best[0]
        self.bin_xy_new = out.copy()
        if np.isnan(out).any():
            return None
        self.bins_world = out
        self.bin_px = self.bin_px_new.copy()
        return out

    def track_bins(self, rgb: np.ndarray, depth: np.ndarray | None, min_shift: float = 0.008,
                   max_shift: float = 0.10, min_frac: float = 0.85) -> list[int]:
        """Re-detect the bins and accept a moved bin only from a complete view (ring pixel count >= ``min_frac`` of
        the reference count, so the arm occluding a bin cannot move it). Returns the indices of bins that moved."""
        if self.bins_world is None or getattr(self, "bin_px", None) is None:
            return []
        old, ref = self.bins_world.copy(), self.bin_px.copy()
        self.bins_world = None
        try:
            self.detect_bins(rgb, depth)
        except Exception:
            pass
        new, px = getattr(self, "bin_xy_new", None), getattr(self, "bin_px_new", np.zeros(3))
        self.bins_world, self.bin_px = old, ref
        moved = []
        cand = new if new is not None else None
        for j in range(3):
            xy = cand[j] if cand is not None else None
            if xy is None or not np.isfinite(xy).all() or px[j] < min_frac * ref[j]:
                continue
            d = float(np.linalg.norm(xy - old[j]))
            if min_shift < d < max_shift:
                self.bins_world[j] = xy
                moved.append(j)
        return moved

    def _bin_wall_mask(self, P: np.ndarray) -> np.ndarray:
        if self.bins_world is None:
            return np.zeros(P.shape[:2], bool)
        m = np.zeros(P.shape[:2], bool)
        for c in self.bins_world:
            d = np.max(np.abs(P[..., :2] - c), axis=-1)
            m |= (d > 0.0365) & (d < 0.050) & (P[..., 2] > 0.004)
        return m

    def detect_marker(self, rgb: np.ndarray, depth: np.ndarray, P: np.ndarray | None = None) -> np.ndarray | None:
        """World position of the magenta wrist marker centre (top surface - radius)."""
        P, lab, _ = self.front(rgb, depth, self.bins_world)
        m = cv2.bitwise_and(lab, 8)
        if not m.any():
            return None
        comps = self._blobs((m.astype(bool) & (P[..., 2] > 0.02)).astype(np.uint8), P, 15)
        if not comps:
            return None
        pts = max(comps, key=len)
        ztop = np.percentile(pts[:, 2], 90)
        top = pts[pts[:, 2] > ztop - 0.004]
        xy = np.median(top[:, :2], axis=0) if len(top) else np.median(pts[:, :2], 0)
        return np.array([xy[0], xy[1], ztop - 0.009])

    def detect_cubes(self, rgb: np.ndarray, depth: np.ndarray, P: np.ndarray | None = None):
        """Returns world positions (3,3) (nan if unseen), yaws (3,), visible (3,).

        Also sets ``self.last_partial`` (3,) bool: the cube was seen but its top face is < ``PARTIAL_FRAC`` of the
        expected pixel area at that depth (typically occluded by the jaw hovering over it): its centroid is biased
        towards the visible sliver, so :meth:`observe` keeps the remembered pose instead.
        """
        P, lab, walls = self.front(rgb, depth, self.bins_world)
        # v3: a resting cube's top is at most at 57 mm (on a bin rim). Anything higher is in the gripper (tracked by
        # forward kinematics) or a mixed arm/cube edge pixel, which used to create phantom cubes 10 cm up.
        ok = (P[..., 2] > 0.008) & (P[..., 2] < MAX_REST_TOP) & (walls == 0)
        pos = np.full((3, 3), np.nan)
        yaw = np.zeros(3)
        vis = np.zeros(3, bool)
        self.last_partial = np.zeros(3, bool)
        self.last_top_xy: list = [None, None, None]
        for i, c in enumerate(COLORS):
            m = (((lab >> i) & 1).astype(bool) & ok).astype(np.uint8)
            # a true opening: OpenCV's MORPH_OPEN shifts the mask by one pixel for even kernels, which let arm pixels next
            # to the cube (already rejected by height) back in and placed the cube 8-13 cm up
            k2 = np.ones((2, 2), np.uint8)
            m = cv2.dilate(cv2.erode(m, k2, anchor=(1, 1)), k2, anchor=(0, 0))
            best = None
            for pts in self._blobs(m, P, 10):
                ext = pts[:, :2].max(0) - pts[:, :2].min(0)
                if ext.max() > 0.05:  # a rim fragment, not a cube
                    continue
                if best is None or len(pts) > len(best):
                    best = pts
            if best is None:
                continue
            ztop = np.percentile(best[:, 2], 85)
            top = best[best[:, 2] > ztop - 0.005]
            if len(top) < 6:
                top = best
            xy = top[:, :2].mean(0)
            pos[i] = [xy[0], xy[1], np.median(top[:, 2]) - CUBE_HALF]
            rng_cam = float(np.linalg.norm(np.r_[xy, np.median(top[:, 2])] - self.cam["pos"]))
            full_px = (2 * CUBE_HALF * self.cam["fx"] / max(rng_cam, 0.05)) ** 2
            self.last_partial[i] = len(top) < PARTIAL_FRAC * full_px
            self.last_top_xy[i] = top[:, :2]
            if len(top) >= 5:
                (cx, cy), (w, h), ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
                yaw[i] = ((math.radians(ang) + math.pi / 4) % (math.pi / 2)) - math.pi / 4
            vis[i] = True
        return pos, yaw, vis

    def seed_cubes(self, rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Initialise the cube memory from a frame taken with the arm parked (nothing occludes the workspace), so a
        later partial view (jaw over a cube) is never the first estimate. Returns the (3,) mask of seeded cubes."""
        cw, yaw, vis = self.detect_cubes(rgb, depth)
        ok = vis & ~self.last_partial
        for i in np.flatnonzero(ok):
            self.last_cube_world[i] = cw[i]
            self.last_yaw[i] = yaw[i]
        return ok

    def _inside_memory(self, i: int, tol: float = 0.003, frac: float = 0.85) -> bool:
        """True if >= ``frac`` of the visible top-face points of cube i fall inside its remembered (world) footprint."""
        mem = self.last_cube_world[i]
        pts = self.last_top_xy[i]
        if pts is None or np.isnan(mem).any():
            return False
        # remembered yaw is base-frame-relative only through the observation; the footprint test uses world yaw
        c, s_ = math.cos(self.last_yaw[i]), math.sin(self.last_yaw[i])
        d = pts - mem[:2]
        u = np.abs(d @ np.array([c, s_]))
        v = np.abs(d @ np.array([-s_, c]))
        return float(np.mean((u < CUBE_HALF + tol) & (v < CUBE_HALF + tol))) >= frac

    # ------------------------------------------------------------------ full observation
    def observe(self, rgb: np.ndarray, depth: np.ndarray, joints: np.ndarray, jaw_cmd: float,
                grasp_pos_base: np.ndarray, touch: np.ndarray | None = None,
                touch_veto: float = 0.6) -> Observation:
        """Build a base-frame :class:`Observation`. ``grasp_pos_base`` comes from forward kinematics.

        ``touch`` (upgrade A) is the proprioceptive contact distribution {none, cube, bin_wall, table}: a jaw blocked
        open by a bin wall or the table is then not mistaken for a held cube.
        """
        P = None            # v3: the compiled front end is shared by every detector (one pass per frame)
        if self.bins_world is None:
            self.detect_bins(rgb, depth)
        cw, yaw, vis = self.detect_cubes(rgb, depth, P)
        bins_b = self.world_to_base(np.c_[self.bins_world, np.zeros(3)])[:, :2] if self.bins_world is not None \
            else np.zeros((3, 2))
        # jaw blocked open while commanded closed => something is between the fingers
        jaw_blocked = jaw_cmd < 0.0 and joints[5] > SPEC.jaw_blocked
        self.last_touch_veto = False
        if jaw_blocked and touch is not None and float(touch[2] + touch[3]) > touch_veto:
            jaw_blocked = False          # stopped by a wall / the table, not by a cube
            self.last_touch_veto = True
        held = np.zeros(3, bool)
        cube_b = np.full((3, 3), np.nan)
        for i in range(3):
            if vis[i]:
                cube_b[i] = self.world_to_base(cw[i])
                if self.last_partial[i] and self._inside_memory(i):
                    # partial view (jaw over the cube) and the visible sliver lies inside the remembered footprint:
                    # the cube has not moved, keep the full-view estimate (the sliver centroid is biased)
                    cube_b[i] = self.world_to_base(self.last_cube_world[i])
                    yaw[i] = self.last_yaw[i]
        if jaw_blocked and self.last_held >= 0:
            # the jaw has stayed blocked since the grasp: the cube in it cannot have changed identity
            # (re-associating by distance swapped identities when carrying over another cube)
            held[self.last_held] = True
        elif jaw_blocked:
            # held cube = the one closest to the grasp point (visible), or an occluded one last seen nearby
            d = np.full(3, np.inf)
            for i in range(3):
                ref = cube_b[i] if vis[i] else (self.world_to_base(self.last_cube_world[i])
                                                 if not np.isnan(self.last_cube_world[i]).any() else None)
                if ref is not None:
                    d[i] = np.linalg.norm(ref[:2] - grasp_pos_base[:2]) + (0.0 if vis[i] else 0.005)
                if self.last_held == i:  # strong prior: the cube we were holding is still the one in the jaw
                    d[i] -= 0.05
            k = int(np.argmin(d))
            if d[k] < 0.12:  # the jaw is physically blocked, so *some* cube is in it: take the nearest
                held[k] = True
        for i in range(3):
            if held[i]:
                # a held cube is mostly occluded by the jaw: forward kinematics is the reliable estimate
                cube_b[i] = grasp_pos_base - np.array([0, 0, 0.0075])
            elif not vis[i]:
                if not np.isnan(self.last_cube_world[i]).any():
                    if self.last_held == i:
                        # v3: just released and hidden under the open gripper: it fell straight down. Keeping the
                        # carried height made a correctly placed cube look unsorted, and it was picked out again.
                        w = self.last_cube_world[i]
                        over = self.bins_world is not None and bool(
                            np.any(np.max(np.abs(self.bins_world - w[:2]), axis=1) < 0.036))
                        w[2] = CUBE_HALF + (0.002 if over else 0.0)
                    cube_b[i] = self.world_to_base(self.last_cube_world[i])
                    yaw[i] = self.last_yaw[i]
                else:
                    cube_b[i] = np.array([0.0, -0.2, CUBE_HALF])
        self.last_held = int(np.flatnonzero(held)[0]) if held.any() else -1
        self.age = np.where(vis | held, 0, np.minimum(self.age + 1, 40))       # observations since last seen
        # memory (world frame)
        for i in range(3):
            if vis[i] or held[i]:
                self.last_cube_world[i] = self.base_to_world(cube_b[i])
                self.last_yaw[i] = yaw[i]
        in_bin = np.zeros((3, 3), bool)
        for i in range(3):
            for j in range(3):
                if SPEC.name != "so100":  # v2 sorted rule: inside the footprint and below the rim (not on it)
                    in_bin[i, j] = (not held[i]) and np.all(np.abs(cube_b[i, :2] - bins_b[j]) < 0.032) \
                        and cube_b[i, 2] < 0.03
                else:
                    in_bin[i, j] = (not held[i]) and np.all(np.abs(cube_b[i, :2] - bins_b[j]) < BIN_INNER_HALF) \
                        and cube_b[i, 2] < 0.045
        marker = self.detect_marker(rgb, depth, P)
        return Observation(joints=np.asarray(joints, float).copy(), cube_pos=cube_b,
                           cube_yaw=yaw - self.base[2], cube_visible=vis, held=held, in_bin=in_bin,
                           bin_xy=bins_b, marker_world=marker, 
                           extra=dict(bin_yaw=-float(self.base[2]), age=self.age.copy()))

    def reset(self) -> None:
        self.last_held = -1
        self.bins_world = None
        self.last_cube_world = np.full((3, 3), np.nan)
        self.last_yaw = np.zeros(3)
