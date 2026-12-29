"""Live scene measurement while the operator lays out cubes and bins (arm limp, torque off).

A helper thread finds the overhead camera's position, the six objects and anything that does not belong there, over and
over. ``scripts/run_real.py --any-layout`` shows it in an OpenCV window, the robot station (visor/app/station.py) in
Mission Control. A trial has a prescribed layout: :class:`TargetCheck` compares with it."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np


LOOK_S, FOLLOW_S = 1.0, 120.0       # the scene is measured at least this often, the camera's position much less: ``moved`` compares with the picture of the last time


def _small(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)


def changed(a: np.ndarray, b: np.ndarray) -> bool:
    """Something in the picture is different (a cube pushed by 2 mm is enough)."""
    import cv2
    d = cv2.resize(a, (60, 34), interpolation=cv2.INTER_AREA) - cv2.resize(b, (60, 34), interpolation=cv2.INTER_AREA)
    return bool(np.abs(d - np.median(d)).max() > 4.5 or abs(np.median(d)) > 4.5)       # noise of the real camera: up to 3


def moved(a: np.ndarray, b: np.ndarray, px: float = 0.35) -> bool:
    """The camera itself moved: half of the grain points that can be followed from ``a`` to ``b`` are shifted (a hand or a
    cube moves or hides only some). In pixels of the small picture; 0.35 is about 1 mm on the table."""
    import cv2
    a, b = cv2.GaussianBlur(a, (0, 0), 1).astype(np.uint8), cv2.GaussianBlur(b, (0, 0), 1).astype(np.uint8)
    p = cv2.goodFeaturesToTrack(a, 200, 0.0005, 18)
    if p is None or len(p) < 20:
        return True                                          # nothing to hold on to: measure properly
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    d = np.linalg.norm((q - p)[:, 0], axis=1)[ok.ravel() > 0]
    return len(d) < 20 or float(np.median(d)) > px


DARK = 30.0                  # mean brightness of the picture (of 255); the lit table gives 105 to 147, the lamp off 10
LIGHT_OK = (0.70, 1.45)      # light on the table compared with the calibration; outside, the camera is fitted to it


class LiveScene:
    """``loose``: the table top or the light was changed on purpose (a changed-condition trial). The camera then keeps its
    last measured position when the wood grain cannot be seen, and nothing is compared with the bare table."""

    def __init__(self, be, check, calib_dir, loose: bool = False):
        self.be, self.check, self.calib_dir, self.loose = be, check, Path(calib_dir), loose
        self.now = dict(r=None, msg="measuring ...", cam=dict(be.cam, roi=None), mm=getattr(be, "cam_shift_mm", 0.0), t=0.0, error=None, light=None)
        self.end = threading.Event()
        self.th = threading.Thread(target=self._measure, name="scene", daemon=True)
        self.th.start()

    def _measure(self) -> None:
        from visor.hw.wood import follow
        t_cam = t_look = 0.0
        at = seen = was = None                               # small pictures: when the camera was located, when the scene was measured
        while not self.end.is_set():
            now = self.now
            try:
                f = self.be.camera.read()
                p = _small(f.rgb)
                again = now["msg"] or now["error"] or now["r"] is None or self.loose != was or time.time() - t_look > LOOK_S
                if not again and not changed(seen, p):
                    self.end.wait(0.1)
                    continue
                t_look = time.time()
                t, rgb, cam, mm, msg, loose = min(time.time(), f.t if hasattr(f, "t") else time.time()), f.rgb, now["cam"], now["mm"], "", self.loose
                q = self.be.robot.read_state().q
                if at is None or now["msg"] or now["error"] or time.time() - t_cam > FOLLOW_S or moved(at, p):
                    new, d, _ = follow(self.calib_dir, cam, rgb)
                    t_cam, at = time.time(), p
                    if new is not None:
                        cam, mm = new, d
                    elif float(rgb[::8, ::8].mean()) < DARK:
                        msg = "TOO DARK: switch the lamp on"
                    elif not loose:
                        msg = "CAMERA: moved too far or covered - turn it back towards the table"
                r = None if msg else self.check.look(rgb, cam, q, loose)
                self.now = dict(r=r, msg=msg, cam=cam, mm=mm, t=t, error=None, light=None if msg or loose else self._light(rgb, cam))
                seen, was = p, loose
                self.end.wait(0.2 if msg == "" else 0.5)
            except Exception as e:                                # never start on an old measurement; try again
                self.now = dict(now, r=None, error=e)
                self.end.wait(0.5)

    def _light(self, rgb: np.ndarray, cam: dict) -> float | None:
        """Light on the bare table compared with the calibration picture (1 = the same)."""
        ref = getattr(self.check, "base", self.check)          # a trial's TargetCheck wraps the scene check
        if not hasattr(ref, "empty"):
            return None
        import cv2
        from visor.hw.scene_check import warp
        e = warp(ref.empty, ref.ref_cam, cam)
        m = np.zeros(e.shape[:2], bool)
        m[::2, ::2] = True
        return float(light_of(cv2.resize(rgb, (e.shape[1], e.shape[0]), interpolation=cv2.INTER_AREA), e, m)[0].mean())

    def ready(self, after: float = 0.0) -> bool:
        """The scene is fine in a picture taken later than ``after``."""
        s = self.now
        return s["error"] is None and s["r"] is not None and bool(s["r"]["ok"]) and s["t"] > after

    def take(self) -> dict:
        """Use the newest measurement for the run: camera position and crop go to the backend."""
        s, be = self.now, self.be
        be._st = be.robot.read_state()
        be.cam, be.cam_shift_mm = dict(s["cam"], roi=s["r"]["roi"]), s["mm"]
        print(f"[camera] {s['mm']:.0f} mm from where it was calibrated, corrected")
        return s["r"]

    def close(self, wait: bool = True) -> None:
        self.end.set()
        if wait:
            self.th.join(timeout=5)


class TargetCheck:
    """A trial's prescribed layout: every object within the placement tolerance and nothing else on the table."""

    def __init__(self, base_check, target: dict):
        self.base, self.target = base_check, target

    def look(self, rgb, cam, q, loose: bool = False) -> dict:
        from visor.finale import guide
        r = self.base.look(rgb, cam, q, loose)
        m = dict(cube_xy=r["cube_xy"], cube_yaw=r["cube_yaw"], bin_xy=r["bin_xy"])
        st = guide.compare(self.target, m)
        bad = [o for o in st["objects"] if not o["ok"]]
        lost, turn = [o["name"] for o in bad if not o["found"]], [o["name"] for o in bad if o["found"] and o["hint"].startswith("turn")]
        move = [o["name"] for o in bad if o["found"] and o["name"] not in turn]
        why = ("not seen: " + ", ".join(lost) if lost else "take the red box away" if r["strangers"] else
               "follow the arrows: " + ", ".join(move) if move else "turn the " + ", ".join(turn) if turn else "")
        free = r["ok"]                                           # as a free layout: reachable, spaced, nothing else there
        return dict(r, ok=not why, why=why, status=st, measured=m, free=free, target=self.target)


def picture(rgb: np.ndarray, s: dict) -> np.ndarray:
    """BGR picture for Mission Control of a :class:`LiveScene` measurement ``s``."""
    from visor.hw.scene_check import draw
    r = s["r"]
    if r is None or "target" not in r:
        return draw(rgb, r, s["msg"], app=True)
    import cv2
    from visor.finale import guide
    img = guide.overlay(rgb, dict(s["cam"]), r["target"], r["status"], r["measured"])[..., ::-1].copy()
    for x, y, w, h, _ in r["strangers"]:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(img, "take this away", (x + 4, max(16, y + 18)), 0, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def reason(r: dict | None) -> str:
    from visor.hw.scene_check import hint
    return "" if r is None else r["why"] if "why" in r else hint(r)


def with_layout(scfg, r: dict):
    """The scene description with what the camera measured (for the log only)."""
    from dataclasses import replace
    return replace(scfg, cube_xy=r["cube_xy"].round(4).tolist(), cube_yaw=r["cube_yaw"].round(3).tolist(), bin_xy=r["bin_xy"].round(4).tolist())


# ---------------------------------------------------------------------- another lamp
def light_of(rgb: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """(colour of the light per channel compared with the calibration picture, share of table pixels blown out now but not there)."""
    a, b = rgb[mask].astype(float), ref[mask].astype(float)
    ok = (a.max(1) < 250) & (b.max(1) < 250) & (b.min(1) > 12)
    k = np.median(a[ok] / b[ok], axis=0) if ok.sum() > 500 else np.ones(3) * 2.0
    return k, float(((a.max(1) >= 250) & (b.max(1) < 240)).mean())


def fit_light(camera, check, cam: dict, shot=None, wait: float = 0.6) -> str:
    """Bring a changed light back to what the colour detection knows: exposure in steps of two against blown-out pictures
    or darkness, the rest per colour channel in software. ``check``: SceneCheck (its bare table is the reference)."""
    from visor.hw.scene_check import warp
    import cv2
    shot = shot or (lambda: camera.read().rgb)
    ref = cv2.resize(warp(check.empty, check.ref_cam, cam), (cam["w"], cam["h"]), interpolation=cv2.INTER_LINEAR)
    m = np.zeros(ref.shape[:2], bool)
    m[::4, ::4] = True
    e0 = float(getattr(camera, "exposure", None) if getattr(camera, "exposure", None) is not None else camera.locked_settings.get("exposure", -4.0))
    camera.soft, e = None, e0
    for _ in range(4):
        time.sleep(wait)
        k, burnt = light_of(shot(), ref, m)
        v = float(k.mean())
        step = -1 if burnt > 0.04 or v > 1.6 else 1 if v < 0.42 and burnt < 0.005 else 0
        if not step or not -11 <= e + step <= 0:
            break
        e += step
        camera.set_exposure(e)
    k, burnt = light_of(shot(), ref, m)
    g = np.clip(1.0 / np.maximum(k, 0.05), 0.5, 2.6)
    camera.soft = None if np.abs(g - 1).max() < 0.06 else g
    return f"exposure {e0:g} to {e:g}, colours x{g[0]:.2f} x{g[1]:.2f} x{g[2]:.2f}" + (", still too bright: turn the lamp away" if burnt > 0.04 else "")
