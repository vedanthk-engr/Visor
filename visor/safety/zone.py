"""Exclusion-zone monitor: a hand or person entering the workspace seen by the overhead camera -> safety hold.

Method (quarter-resolution picture, ~1 ms per frame):

1. **Expected arm.** The arm is drawn from forward kinematics into the picture (``ArmMask``, the same projection
   perception uses) and dilated; everything under it is ignored, including the cube the gripper carries.
2. **Background.** A running background of the empty scene (cubes and bins included) is learnt from the frames,
   only where nothing foreign is seen. A global light change (lamp on, clouds) is removed first: the median brightness
   gain and the median colour shift between frame and background are divided / subtracted out; a change over most of
   the picture re-learns the background instead of raising an alarm.
3. **Foreground.** Colour (chromaticity) change, or a brightness change too large for a shadow.
   Not foreground: a pixel that got brighter and now looks like the bare table. That is the arm's own shadow (parked
   arm, learnt into the background) moving away, or a cube that was taken away; nothing has covered the table there.
4. **Intrusion.** A foreground blob larger than a few cubes that comes from outside - within a band of the picture
   edge, or touching the ignored arm region (a forearm reaching in next to the robot is partly hidden under it) - or
   a palm-sized blob anywhere. Cubes that the arm moves and dropped cubes are far below that size.

On intrusion the monitor reports ``intrusion`` and the caller holds the arm (``safety_hold``). It reports ``clear``
again only after the zone has been free for ``clear_s`` (1 s) **and** the operator has confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from visor.perception.rgb_estimator import surface_reference


@dataclass
class ZoneConfig:
    scale: int = 4                 # work on a 1/scale picture
    arm_dilate_px: int = 5         # work pixels around the projected arm that are ignored
    chroma_thr: float = 0.045      # |delta (r, g) chromaticity|
    bright_hi: float = 1.45        # brightness ratio above this is foreground (a shadow only darkens)
    bright_lo: float = 0.30        # ... below this too (deeper than any shadow of the arm)
    min_area: int = 260            # work px (~25 cm^2 at the C270's 78 cm): the smallest piece of hand that counts
    big_area: int = 1000           # a blob this large (about one palm) counts anywhere
    border_px: int = 10            # "comes from outside": within this band of the picture edge (a dark glove against a
                                   # dark table edge loses contrast in the last few pixels) ...
    arm_touch_px: int = 2          # ... or touching the ignored arm region (a hand reaching in beside the arm)
    uncover: bool = True           # brighter than the background and table-coloured = table uncovered, not an intruder
    table_chroma: float = 0.030    # ... |delta chromaticity| to the table colour
    table_bright: tuple = (0.55, 1.25)   # ... brightness relative to the table (low end: still in half shadow)
    unknown_base_px: int = 36      # arm margin until the base pose is calibrated (base up to 4 cm / 15 deg off nominal)
    alpha: float = 0.08            # background learning rate per frame
    relearn_frac: float = 0.45     # foreground over this fraction of the picture = global change: re-learn
    clear_s: float = 1.0           # free this long before a resume may be confirmed


class CameraWatch:
    """Has the camera itself moved since ``reset``? Follows spots of wood grain; when most of them shift together, it has.
    Works at half size; objects, hands and the arm move only some of the spots."""
    MOVED_PX, FRAMES = 2.5, 3

    def __init__(self):
        self.ref, self.pts, self.n = None, None, 0

    @staticmethod
    def _gray(rgb):
        return cv2.cvtColor(cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    def reset(self, rgb, arm=None) -> None:
        self.ref, self.n = self._gray(rgb), 0
        ok = np.full(self.ref.shape, 255, np.uint8) if arm is None else np.where(cv2.dilate(arm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0, 0, 255).astype(np.uint8)
        self.pts = cv2.goodFeaturesToTrack(self.ref, 200, 0.01, 12, mask=ok)

    def update(self, rgb, arm=None) -> bool:
        if self.pts is None or len(self.pts) < 20:
            return False
        P = self.pts
        if arm is not None:
            p = P[:, 0].astype(int)
            P = P[~arm[p[:, 1], p[:, 0]]]
        if len(P) < 20:
            return False
        Q, st, err = cv2.calcOpticalFlowPyrLK(self.ref, self._gray(rgb), P, None, winSize=(21, 21), maxLevel=4)
        g = (st[:, 0] > 0) & (err[:, 0] < 20)
        hit = False                                       # (moved a long way, view covered: the foreground blobs see that)
        if g.sum() >= max(15, 0.4 * len(P)):
            M, inl = cv2.estimateAffinePartial2D(P[g], Q[g], method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if M is not None and inl.sum() > 0.5 * g.sum():
                k = inl[:, 0] > 0
                hit = float(np.median(np.linalg.norm((Q[g] - P[g])[k, 0], axis=1))) > self.MOVED_PX
        self.n = self.n + 1 if hit else 0
        return self.n >= self.FRAMES


class ZoneMonitor:
    """``update(t, rgb, q)`` per overhead frame; ``q`` = measured joints (for the expected-arm mask)."""

    def __init__(self, cam: dict, base_pose=(0.0, 0.22, 0.0), ik=None, cfg: ZoneConfig | None = None):
        from visor.perception.rgb_estimator import RGBEstimator
        self.cfg = cfg or ZoneConfig()
        self.est = RGBEstimator(cam, base_pose, ik)
        self.est.SCALE = self.cfg.scale
        self.bg: np.ndarray | None = None
        self.state = "clear"           # clear | intrusion | waiting_confirm
        self.free_since: float | None = None
        self.last: dict = {}
        self.n_intrusions = 0
        self.mask: np.ndarray | None = None
        self.table: tuple | None = None   # (brightness, r, g chromaticity) of the bare table
        self.base_known = True
        self._nominal = tuple(base_pose)
        self.watch = CameraWatch()
        self._spot = False
        self.first: np.ndarray | None = None      # real arm: the background as it was at the start
        self._prev, self.still_since = None, None

    def set_base(self, base_pose=None) -> None:
        """Arm base pose in the world (from the wiggle calibration) for the expected-arm mask. None = not calibrated
        yet: the arm is expected around the nominal pose, with a wide margin."""
        self.base_known = base_pose is not None
        self.est.set_base_pose(base_pose if base_pose is not None else self._nominal)

    # ------------------------------------------------------------------ helpers
    def _small(self, rgb: np.ndarray) -> np.ndarray:
        s = self.cfg.scale
        return cv2.resize(rgb, (rgb.shape[1] // s, rgb.shape[0] // s), interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0

    def _arm(self, q, shape) -> np.ndarray:
        if q is None or self.est.arm is None:
            return np.zeros(shape, bool)
        self.est.update_arm(q)
        m = self.est.arm_small
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        k = 2 * (self.cfg.arm_dilate_px if self.base_known else self.cfg.unknown_base_px) + 1
        return cv2.dilate(m, np.ones((k, k), np.uint8)) > 0

    def reset(self, rgb: np.ndarray, q=None) -> None:
        """Start (or restart) with a frame of the empty workspace (arm parked)."""
        self.bg = self._small(rgb)
        self.table = self._table(self.bg)
        if self.est.surface and q is not None:
            # real rig, white arm on brown wood: what the arm hides now is expected to look like the wood around it, not
            # like the arm (otherwise the bare table is an intruder as soon as the arm unfolds)
            m = cv2.dilate(self._arm(q, self.bg.shape[:2]).astype(np.uint8), np.ones((5, 5), np.uint8))
            self.bg = cv2.inpaint(np.clip(self.bg, 0, 255).astype(np.uint8), m, 5, cv2.INPAINT_TELEA).astype(np.float32) + 1.0
            self.first = self.bg.copy()
            self.watch.reset(rgb, cv2.resize(self._arm(q, self.bg.shape[:2]).astype(np.uint8), (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=0) > 0)
        self.state, self.free_since, self.last = "clear", None, {}

    @staticmethod
    def _table(bg: np.ndarray) -> tuple:
        """The table is the most common colour of the empty scene: median around the peak of the brightness histogram."""
        L = bg.sum(2)
        n, e = np.histogram(L, bins=32, range=(0.0, 771.0))
        k = int(np.argmax(n))
        px = bg[(L >= e[max(0, k - 1)]) & (L <= e[min(32, k + 2)])]
        S = px.sum(1)
        return float(np.median(S)), float(np.median(px[:, 0] / S)), float(np.median(px[:, 1] / S))

    # ------------------------------------------------------------------ per frame
    def foreground(self, f: np.ndarray, arm: np.ndarray, bg: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
        """Foreground mask (work size) and whether the change was global (re-learn)."""
        bg = self.bg if bg is None else bg
        Lf, Lb = f.sum(2), bg.sum(2)
        ok = ~arm
        roi = self.est.roi_mask(*f.shape[:2])
        if roi is not None:                      # cropped to the layout: what lies or moves outside does not count
            ok &= roi
        gain = float(np.median((Lf / Lb)[ok])) if ok.any() else 1.0
        cf, cb = f[..., :2] / Lf[..., None], bg[..., :2] / Lb[..., None]
        shift = np.median((cf - cb)[ok], axis=0) if ok.any() else np.zeros(2)
        dch = np.linalg.norm(cf - cb - shift, axis=2)
        ratio = (Lf / gain) / Lb
        fg = ((dch > self.cfg.chroma_thr) | (ratio > self.cfg.bright_hi) | (ratio < self.cfg.bright_lo)) & ok
        if self.est.surface:
            # brown wood in shadow: darker, and redder because the bluish daylight is what the arm keeps off. Skin, grey
            # and light sleeves differ from that in brightness or in the direction of the colour change.
            dr, dg = (cf - cb - shift)[..., 0], (cf - cb - shift)[..., 1]
            # the black floor of a bin in the arm's shadow: almost no light, its colour means nothing. A hand is brighter.
            fg &= ~((bg.max(2) < 100) & (Lf / gain < 1.1 * Lb))
            # a cube was here and now there is wood (in shadow or not): taken away by the arm, nothing has come in
            w = surface_reference(np.clip(f, 0, 255).astype(np.uint8))
            w = w[..., :2] / w.sum(2)[..., None]
            was = np.linalg.norm(cb - w, axis=2) > 0.07
            fg &= ~(was & (np.linalg.norm(cf - w, axis=2) < 0.035) & (ratio < self.cfg.bright_hi))
            fg &= ~((ratio > self.cfg.bright_lo) & (ratio < 0.92) & (dr > 0.0) & (dr < 0.17) & (dg > -0.05) & (dg < 0.01))
        if self.cfg.uncover and self.table is not None:
            T, r, g = self.table
            lt = (Lf / gain) / T
            dt = np.hypot(cf[..., 0] - shift[0] - r, cf[..., 1] - shift[1] - g)
            lo, hi = self.cfg.table_bright
            fg &= ~((ratio > 1.05) & (dt < self.cfg.table_chroma) & (lt > lo) & (lt < hi))
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        glob = fg.sum() > self.cfg.relearn_frac * (fg.size if roi is None else roi.sum()) or abs(np.log(max(gain, 1e-3))) > np.log(1.8)
        return fg, glob

    def move_camera(self, cam: dict, rgb: np.ndarray, q=None) -> None:
        """The camera hangs somewhere else now: background = this picture, and under the arm the old one, warped."""
        from visor.hw.scene_check import warp
        old = warp(self.bg, dict(self.est.cam), cam)
        self.est.set_camera(cam)
        self.bg = self._small(rgb)
        arm = self._arm(q, self.bg.shape[:2])
        self.bg[arm] = old[arm]
        self.first = self.bg.copy()
        self.table = self._table(self.bg)
        self.watch.reset(rgb, cv2.resize(arm.astype(np.uint8), (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=0) > 0)
        self.state, self.free_since, self.last, self._prev, self.still_since = "clear", None, {}, None, None

    def _stillness(self, t: float, f: np.ndarray) -> None:
        moving = self._prev is None or self._prev.shape != f.shape or (np.abs(f - self._prev).max(2) > 30).sum() > 40
        self.still_since = None if moving else (t if self.still_since is None else self.still_since)
        self._prev = f

    def still(self, t: float) -> bool:
        """Nothing at all has moved in the picture for ``clear_s``."""
        return self.still_since is not None and t - self.still_since >= self.cfg.clear_s

    def update(self, t: float, rgb: np.ndarray, q=None) -> dict:
        f = self._small(rgb)
        if self.bg is None or self.bg.shape != f.shape:
            self.reset(rgb, q)
            return dict(state=self.state, intrusion=False, area=0)
        arm = self._arm(q, f.shape[:2])
        fg, glob = self.foreground(f, arm)
        if self.first is not None and not glob and fg.sum() >= self.cfg.min_area:
            fg &= self.foreground(f, arm, self.first)[0]        # looks as it did at the start (a shadow has gone): nothing there
        moved = False
        if self.est.surface:                     # real arm: a covered or moved camera is no reason to go on
            self._stillness(t, f)
            moved = self.watch.update(rgb, cv2.resize(arm.astype(np.uint8), (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=0) > 0)
        elif glob:                               # lamp switched, camera re-exposed: learn the new scene
            self.bg = f.copy()
            self.table = self._table(self.bg)
            fg[:] = False
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        h, w = fg.shape
        b = self.cfg.border_px
        k2 = 2 * self.cfg.arm_touch_px + 1
        near_arm = cv2.dilate(arm.astype(np.uint8), np.ones((k2, k2), np.uint8)) > 0
        touch = set(np.unique(lab[near_arm & (lab > 0)]).tolist())
        roi = self.est.roi_mask(h, w)
        if roi is not None:                      # coming in across the edge of the crop is coming from outside
            edge = roi & (cv2.erode(roi.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8), borderValue=0) == 0)
            touch |= set(np.unique(lab[edge & (lab > 0)]).tolist())
        hits = []
        for k in range(1, n):
            x, y, bw, bh, area = st[k]
            border = x <= b or y <= b or x + bw >= w - b or y + bh >= h - b or k in touch
            if (area >= self.cfg.min_area and border) or area >= self.cfg.big_area:
                hits.append(dict(x=int(x), y=int(y), w=int(bw), h=int(bh), area=int(area), border=bool(border)))
        if self.est.surface and (glob or moved):
            hits.append(dict(x=0, y=0, w=int(w), h=int(h), area=int(w * h), border=True))
        if self.est.surface:                     # a small spot in one single picture is the arm's cable or shadow in fast motion
            small = bool(hits) and max(x["area"] for x in hits) < 2 * self.cfg.min_area
            first, self._spot = small and not self._spot and self.state == "clear", small
            if first:
                hits = []
        intr = bool(hits)
        keep = ~arm & ~(lab > 0)                 # learn the background where nothing foreign and no arm is
        a = 0.0 if self.est.surface and intr else self.cfg.alpha
        self.bg[keep] = (1 - a) * self.bg[keep] + a * f[keep]
        if intr:
            if self.state == "clear":
                self.n_intrusions += 1
            self.state, self.free_since = "intrusion", None
        elif self.state == "intrusion":
            self.state, self.free_since = "waiting_confirm", t
        self.mask = fg
        clear_for = 0.0 if self.free_since is None else t - self.free_since
        self.last = dict(state=self.state, intrusion=intr, blobs=hits, area=int(sum(x["area"] for x in hits)),
                         clear_for=round(clear_for, 2), relearned=bool(glob and not self.est.surface), camera_moved=bool(moved), can_resume=self.can_resume(t))
        return self.last

    def can_resume(self, t: float) -> bool:
        return self.state == "waiting_confirm" and self.free_since is not None and t - self.free_since >= self.cfg.clear_s

    def confirm(self, t: float) -> bool:
        """The operator confirms the zone is clear. Accepted only after ``clear_s`` without an intrusion."""
        if self.can_resume(t):
            self.state, self.free_since = "clear", None
            return True
        return False
