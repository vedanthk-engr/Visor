"""Real arm, objects laid out anywhere: is this scene one the arm can sort, and is the table free of anything else?

``SceneCheck.look`` finds the three cubes and three bins, tests each for reach and spacing (the limits of the trained
scenes), and compares the rest of the picture with the bare table (the calibration picture with every object painted out,
warped to where the camera hangs now). A hand, tool or cable that lies there BEFORE the start is found that way; the
exclusion zone only sees what comes in afterwards."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from visor.control.ik import IKSolver
from visor.hw.camera_guard import MIN_BIN_REACH, MIN_CUBE_REACH
from visor.perception.rgb_estimator import RGBEstimator
from visor.safety.zone import ZoneMonitor

NAMES = ("red", "green", "blue")
GAP = {("cube", "cube"): 0.050, ("bin", "cube"): 0.080, ("bin", "bin"): 0.105}      # between centres, m
CROP_MARGIN = 0.03          # m around every object that still counts
WORK_SIDE, WORK_FRONT, WORK_BACK = 0.27, 0.29, 0.10        # m from the arm base: everything the arm can sort (reach 23.5 cm + bin)
STRANGER_PX = 200           # quarter-size pixels: the real table never gave more than 135, a hand gives 2000


def warp(img: np.ndarray, old: dict, new: dict) -> np.ndarray:
    """``img`` of the table seen by camera ``old``, as camera ``new`` would see it."""
    h, w = img.shape[:2]
    s = new["w"] / w
    v, u = np.mgrid[0:h, 0:w]
    uv = (np.c_[u.ravel(), v.ravel()] + 0.5) * s - 0.5
    m = (RGBEstimator(old).project(RGBEstimator(new).ray_plane(uv, 0.0)) + 0.5) / s - 0.5
    m = m.reshape(h, w, 2).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def plain(img: np.ndarray, skip: np.ndarray) -> np.ndarray:
    """The bare table alone: a smooth fit (cubic in x and y, per channel) of the wood's colour and light, without what
    stands, hangs or throws a shadow in ``img``. ``skip``: pixels known to be something else."""
    h, w = skip.shape
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    A = np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1).astype(np.float32)
    L = np.log(cv2.GaussianBlur(img, (0, 0), 2).astype(np.float32) + 1.0)
    ok = ~skip
    for _ in range(8):
        C = np.linalg.lstsq(A[ok][::7], L[ok][::7], rcond=None)[0]
        e = L - A @ C
        ok = ~skip & (np.abs(e).max(2) < max(0.12, 2.0 * float(np.median(np.abs(e[ok])))))
    return np.clip(np.exp(A @ C) - 1.0, 0, 255).astype(np.uint8)


def crop(cubes, bins, base) -> list:
    """Rectangle on the table: the arm's whole work area, always, stretched where an object lies near or beyond its edge."""
    P = np.r_[np.asarray(cubes)[:, :2], np.asarray(bins)[:, :2]]
    r = np.r_[np.full(3, 0.02), np.full(3, 0.065)] + CROP_MARGIN                    # half diagonal of cube, bin
    k = np.isfinite(P).all(1)
    b = np.asarray(base[:2], float)
    lo = np.vstack([P[k] - r[k, None], [b - [WORK_SIDE, WORK_FRONT]]]).min(0)
    hi = np.vstack([P[k] + r[k, None], [b + [WORK_SIDE, WORK_BACK]]]).max(0)
    return [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]


class SceneCheck:
    def __init__(self, base, ref_rgb: np.ndarray, ref_cam: dict, park_q):
        self._spots: dict = {}
        self.base, self.ik, self.ref_cam = tuple(base), IKSolver(), ref_cam
        cubes, bins, _, est = self.find(ref_rgb, ref_cam, park_q)
        m = self._cover(est, cubes, bins) | cv2.dilate(cv2.resize(est.arm_small, (ref_cam["w"], ref_cam["h"]), interpolation=0), np.ones((41, 41), np.uint8))
        small = lambda x: cv2.resize(x, (ref_cam["w"] // 4, ref_cam["h"] // 4), interpolation=cv2.INTER_AREA)
        self.empty = cv2.inpaint(small(ref_rgb), (small(m * 255) > 0).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        # the arm stood upright in that picture: its shadow, the wrist camera and a cable are in it, but not on the table now
        hidden = small(m * 255) > 0
        p = plain(self.empty, hidden)
        off = np.abs(np.log(cv2.blur(self.empty, (3, 3)) + 1.0) - np.log(p + 1.0)).max(2) > 0.22
        off = cv2.morphologyEx((off | hidden).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self.empty = np.where(cv2.dilate(off, np.ones((5, 5), np.uint8))[..., None] > 0, p, self.empty)

    @classmethod
    def load(cls, calib_dir, base, park_q):
        import yaml
        from visor.hw.calibrate import load_camera
        from visor.hw.wood import REF, REF_TABLE
        d = Path(calib_dir)
        t = yaml.safe_load((d / REF_TABLE).read_text(encoding="utf-8"))
        cam = dict(load_camera(d), R=np.asarray(t["R"], float), pos=np.asarray(t["pos"], float))
        return cls(base, cv2.imread(str(d / REF))[..., ::-1].copy(), cam, park_q)

    def find(self, rgb, cam, q):
        """(cube x, y, yaw), bin x, y, bin yaw - NaN where not seen -, estimator."""
        e = RGBEstimator(cam, self.base, ik=self.ik)
        e.update_arm(q)
        b = e.detect_bins(rgb)
        bins = e.bin_xy_new
        e.bins_world = b if b is not None else np.where(np.isfinite(bins), bins, 3.0)
        p, yaw, seen = e.detect_cubes(rgb)
        return np.where(np.asarray(seen)[:, None], np.c_[p[:, :2], yaw], np.nan), bins, e.bin_yaw.copy(), e

    def _cover(self, est, cubes, bins) -> np.ndarray:
        """Picture area of the known objects with their rims and close shadows."""
        m = np.zeros((est.cam["h"], est.cam["w"]), np.uint8)
        for P, half, z in ((bins, est.bin_half, 0.03), (cubes[:, :2], 0.0125, 0.025)):
            for x, y in P[np.isfinite(P).all(1)]:
                r = 1.5 * half + 0.006
                c = np.array([[x + a * r, y + b * r, h] for a in (-1, 1) for b in (-1, 1) for h in (0.0, z)])
                cv2.fillConvexPoly(m, cv2.convexHull(np.round(est.project(c)).astype(np.int32)), 1)
        return m

    def strangers(self, rgb, cam, q, cubes, bins, est=None, min_px: int = STRANGER_PX) -> list:
        """Boxes (x, y, w, h in full pixels, area) of whatever is on the table and is not a known object or the arm."""
        est = est or RGBEstimator(cam, self.base)
        z = ZoneMonitor(cam, self.base, self.ik)
        z.bg = warp(self.empty, self.ref_cam, cam).astype(np.float32) + 1.0
        z.table = z._table(z.bg)
        f = z._small(rgb)
        arm = z._arm(q, f.shape[:2])
        fg, _ = z.foreground(f, arm, margin=z._margin(q, arm))
        known = cv2.resize(self._cover(est, cubes, bins) * 255, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA) > 0
        fg &= ~(cv2.dilate(known.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        _, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        return [tuple(int(v) * 4 for v in s[:4]) + (int(s[4]),) for s in st[1:] if s[4] >= min_px]

    def _reach(self, kind: str, xy, yaw: float) -> str:
        from visor.control.primitives import CARRY_Z, GRASP_Z, HOVER_Z, PLACE_Z
        bx, by, w = self.base
        c, s, d = math.cos(w), math.sin(w), np.subtract(xy, (bx, by))
        p = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        r, lo = float(np.hypot(*p)), MIN_CUBE_REACH if kind == "cube" else MIN_BIN_REACH
        if r < lo:
            return f"{1000 * (lo - r) + 5:.0f} mm further from the arm"
        ways = [self.ik.natural_yaw(p)] if kind == "bin" else [self.ik.best_yaw(p, yaw - w)]
        zs = (PLACE_Z, CARRY_Z) if kind == "bin" else (GRASP_Z, HOVER_Z)
        ok = lambda P: all(self.ik.solve_robust(np.r_[P, z], y, None, allow_tilt=False)[2] for y in ways for z in zs)
        if ok(p):
            return ""
        for mm in range(5, 121, 5):
            if ok(p * (1 - mm / 1000 / r)):
                return f"{mm + 5} mm closer to the arm"
        return "more to the front of the arm"

    def zone(self) -> np.ndarray:
        """Table outline (m) of where a cube can be picked up: ring sector in front of the arm, measured once."""
        if getattr(self, "_zone", None) is None:
            bx, by, w = self.base
            A, out = np.radians(np.arange(-90, 91, 6)), []
            at = lambda a, r: (bx + r * math.sin(a + w), by - r * math.cos(a + w))
            for a in A:
                R = [r for r in np.arange(MIN_CUBE_REACH + 0.002, 0.30, 0.004) if not self._reach("cube", at(a, r), a + w)]
                if R:
                    out.append((a, R[0], R[-1]))
            self._zone = np.array([at(a, r1) for a, _, r1 in out] + [at(a, r0) for a, r0, _ in out[::-1]])
        return self._zone

    def _spot(self, o: dict, objs: list):
        """Nearest place on the table where object ``o`` would be fine, or None."""
        key = (o["name"], tuple(np.round([*o["xy"], *(v for p in objs for v in p["xy"])], 2)))
        if key not in self._spots:
            rest = [p for p in objs if p is not o and np.isfinite(p["xy"]).all() and not (p["hint"] and p["kind"] == "cube")]
            best, a = None, np.linspace(0, 2 * np.pi, 24, endpoint=False)
            for d in np.arange(0.01, 0.40, 0.01):
                for x, y in np.asarray(o["xy"]) + d * np.c_[np.cos(a), np.sin(a)]:
                    r = math.hypot(x - self.base[0], y - self.base[1])
                    lo = MIN_CUBE_REACH if o["kind"] == "cube" else MIN_BIN_REACH
                    if not lo + 0.008 < r < 0.245 or y > self.base[1] - 0.02:
                        continue
                    if any(math.hypot(x - p["xy"][0], y - p["xy"][1]) < GAP[tuple(sorted((o["kind"], p["kind"])))] + 0.01 for p in rest):
                        continue
                    out = 1 + 0.008 / r                                                  # still fine if put 8 mm too far out
                    if not self._reach(o["kind"], (self.base[0] + (x - self.base[0]) * out, self.base[1] + (y - self.base[1]) * out), o["yaw"]):
                        best = (float(x), float(y))
                        break
                if best:
                    break
            if len(self._spots) > 200:
                self._spots.clear()
            self._spots[key] = best
        return self._spots[key]

    def look(self, rgb, cam, q, loose: bool = False) -> dict:
        """dict(ok, objects=[dict(name, kind, i, xy, yaw, hint)], strangers, config for logging). ``loose``: another table top
        or lamp, so the comparison with the bare table says nothing and is left out."""
        cubes, bins, byaw, est = self.find(rgb, cam, q)
        objs = [dict(name=f"{n} {k}", kind=k, i=i, xy=P[i, :2], yaw=float(y[i]), hint="" if np.isfinite(P[i, :2]).all() else "not seen")
                for k, P, y in (("bin", bins, byaw), ("cube", cubes, cubes[:, 2])) for i, n in enumerate(NAMES)]
        seen = [o for o in objs if not o["hint"]]
        for o in seen:
            o["hint"] = self._reach(o["kind"], o["xy"], o["yaw"])
        for k, a in enumerate(seen):
            for b in seen[k + 1:]:
                d = float(np.linalg.norm(a["xy"] - b["xy"]))
                home = a["kind"] == "bin" and b["kind"] == "cube" and a["i"] == b["i"] and d < 0.03     # sorted already
                if home:
                    b["hint"] = ""
                elif d < GAP[(a["kind"], b["kind"])]:
                    m = b if not b["hint"] else a
                    m["hint"] = m["hint"] or f"too close to the {(a if m is b else b)['name']}"
        for o in objs:
            o["spot"] = self._spot(o, objs) if o["hint"] and o["hint"] != "not seen" else None
        roi = crop(cubes, bins, self.base)
        strange = [] if loose else self.strangers(rgb, dict(cam, roi=roi), q, cubes, bins, est)
        return dict(ok=not strange and not any(o["hint"] for o in objs), objects=objs, strangers=strange, est=est, roi=roi, zone=self.zone(),
                    cube_xy=cubes[:, :2], cube_yaw=cubes[:, 2], bin_xy=bins)


def hint(r: dict) -> str:
    """What the operator has to do now, in one line ("" when everything is fine)."""
    if r["ok"]:
        return ""
    miss = [o["name"] for o in r["objects"] if o["hint"] == "not seen"]
    return ("not seen: " + ", ".join(miss) if miss else "take the red box away" if r["strangers"] else
            "move the " + ", ".join(o["name"] for o in r["objects"] if o["hint"]))


def draw(rgb: np.ndarray, r: dict | None, note: str = "", app: bool = False) -> np.ndarray:
    """BGR picture for the operator: green = fine, red = move it. ``app``: Mission Control shows the headline itself."""
    img = rgb[..., ::-1].copy()
    line = note
    if r is not None:
        if r["roi"] is not None:                                  # outside the crop: dark, ignored
            from types import SimpleNamespace
            e = r["est"]
            view = SimpleNamespace(cam=dict(e.cam, roi=r["roi"]), t=e.t, R=e.R, project=e.project)
            m = RGBEstimator.roi_mask(view, *img.shape[:2])
            img = cv2.copyTo(img, m.astype(np.uint8), img >> 2)
        Z = np.round(r["est"].project(np.c_[r["zone"], np.zeros(len(r["zone"]))])).astype(np.int32)
        if any(o["hint"] and o["kind"] == "cube" for o in r["objects"]):         # only while it helps
            tint = img.copy()
            cv2.fillPoly(tint, [Z], (90, 200, 90))
            img = cv2.addWeighted(tint, 0.25, img, 0.75, 0)
            cv2.polylines(img, [Z], True, (120, 230, 120), 2, cv2.LINE_AA)
            u = np.round(r["est"].project(np.r_[r["zone"][len(r["zone"]) // 4], 0.0][None])[0]).astype(int)
            cv2.putText(img, "cubes go in the green area", (int(u[0]) - 90, max(50, int(u[1]) - 10)), 0, 0.55, (120, 230, 120), 2, cv2.LINE_AA)
        for o in r["objects"]:
            if not np.isfinite(o["xy"]).all():
                continue
            h, z = (r["est"].bin_half, 0.03) if o["kind"] == "bin" else (0.0125, 0.025)
            c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
            P = np.array([[o["xy"][0] + c * a - s * b, o["xy"][1] + s * a + c * b, z] for a, b in ((h, h), (h, -h), (-h, -h), (-h, h))])
            uv = np.round(r["est"].project(P)).astype(np.int32)
            col = (60, 60, 255) if o["hint"] else (80, 255, 80)
            cv2.polylines(img, [uv], True, col, 2, cv2.LINE_AA)
            if o["spot"] is not None:                              # arrow to the nearest good place
                T = P + np.r_[np.subtract(o["spot"], o["xy"]), 0.0]
                g = np.round(r["est"].project(T)).astype(np.int32)
                cv2.polylines(img, [g], True, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.arrowedLine(img, tuple(int(v) for v in uv.mean(0)), tuple(int(v) for v in g.mean(0)), (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.12)
                cv2.putText(img, "put it here", (int(g[:, 0].max()) + 6, int(g[:, 1].mean())), 0, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"{o['name']}: {'follow the arrow' if o['spot'] else o['hint'] or 'ok'}", (max(4, int(uv[:, 0].min()) - 20), int(uv[:, 1].min()) - 7), 0, 0.5, col, 1, cv2.LINE_AA)
        for x, y, w, h, _ in r["strangers"]:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.putText(img, "take this away", (x + 4, max(16, y + 18)), 0, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        line = line or ("NOT READY: " + hint(r) if hint(r) else "READY: hands off, press ENTER to start")
    if app:
        return img
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, line + "   (Q = quit)", (10, 21), 0, 0.6, (80, 255, 80) if r is not None and r["ok"] and not note else (60, 60, 255), 2, cv2.LINE_AA)
    return img
