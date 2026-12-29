"""Board calibration: the arm looks at the taped ArUco board with its own wrist camera, from many poses.

Replaces the touches of :mod:`visor.hw.touch` (nobody has to aim a fingertip) and also gives the wrist camera's lens and place
on the gripper. One least-squares fit over all marker corners of all pictures: base (x, y, yaw, height), zero errors of
shoulder lift, elbow and wrist flex, camera mount and lens. MOVES THE ARM slowly, always through RealSafety, on paths that
are checked beforehand; any key makes it stop and hold. A part of the pictures is kept out of the fit to test it.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from visor.hw.calib_targets import aruco_board, aruco_board_offset, aruco_dictionary
from visor.robot_spec import SPEC

CV_TO_MJ = np.diag([1.0, -1.0, -1.0])
N_POSES, N_TEST = 34, 7
CLEAR_Z, CAM_CLEAR_MM = 0.050, 12.0             # planned fingertip height and camera distance: zeros may still be ~5 deg off
STEP_RAD = 0.018                                # per 50 ms tick (0.36 rad/s)
# errors on the board (picture error x distance / focal length); the touch limit is 3 mm rms
MAX_RMS_MM, MAX_TEST_MM, MAX_BASE_CHANGE_MM = 2.25, 3.0, 2.0
MIN_PICTURES, MIN_POINTS = 16, 260
DISTANCE = 0.21                                 # m, typical, lens to board
MAX_ZERO_DEG = 25.0


class Stopped(RuntimeError):
    """A person or the safety layer stopped the motion. The arm holds its pose."""


# ---------------------------------------------------------------------- picture -> board points
def board_points(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marker corners seen: (N,2) on the board in metres (centre origin, y away from the title edge's side) and (N,2) pixels."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod, p.cornerRefinementWinSize = cv2.aruco.CORNER_REFINE_SUBPIX, 3
    c, ids, _ = cv2.aruco.ArucoDetector(aruco_dictionary(), p).detectMarkers(g)
    if ids is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    h, w = g.shape
    ok = [k for k, q in enumerate(c) if int(np.ravel(ids[k])[0]) < 12 and q.min() > 3 and q[..., 0].max() < w - 4 and q[..., 1].max() < h - 4]
    if not ok:
        return np.zeros((0, 2)), np.zeros((0, 2))
    o, i = aruco_board().matchImagePoints([c[k] for k in ok], ids[ok])
    o, off = o.reshape(-1, 3), aruco_board_offset()
    return np.c_[o[:, 0] - off[0], -(o[:, 1] - off[1])].astype(float), i.reshape(-1, 2).astype(float)


# ---------------------------------------------------------------------- fit
class Fit:
    """x = base x, y, yaw, height | zeros lift, elbow, wrist flex | mount turn (3), shift (3) | f, cx, cy (relative) | k1, k2"""
    PRIOR = np.r_[[1.0] * 3, 0.01, np.radians([15] * 3), np.radians([6] * 3), [0.004] * 3, 0.10, 0.05, 0.05, 0.15, 0.05]

    def __init__(self, ik, nominal: dict, w: int, h: int, base0, board_y: float = 0.0, tip_px=None, touches=None):
        """``tip_px``: where the fixed fingertip is in the (640 px wide) picture. It ties the camera to the finger, which the board
        alone does not do well (7 mm error on the real arm). ``touches``: (joint angles, points) of a touch calibration; the board
        may have been shifted since, so only a rigid shift ``x[18:]`` separates them."""
        from visor.hw.touch import TIP_LOCAL
        q = np.array([0, 0, 0, 0.5, 1.6])
        p, R = ik.fk(q)
        self.tip = R.T @ (ik.fk_point(q, SPEC.fixed_jaw_body, TIP_LOCAL) - p)            # in the grasp-point frame
        self.tip_px, self.touches = tip_px, touches
        self.ik, self.nom, self.board_y = ik, nominal, board_y
        self.s = w / nominal["w"]
        self.w, self.h = w, h
        self.base0 = np.r_[base0, 0.0]

    def cam(self, x) -> dict:
        f = self.nom["fx"] * self.s * (1 + x[13])
        d0 = np.asarray(self.nom["dist"], float)
        return dict(fx=f, fy=f, cx=self.w / 2 - 0.5 + x[14] * self.w, cy=self.h / 2 - 0.5 + x[15] * self.w, w=self.w, h=self.h, px_offset=0.0,
                    dist=np.array([d0[0] + x[16], x[17], 0, 0, 0]), R=np.asarray(self.nom["R"]) @ cv2.Rodrigues(x[7:10])[0],
                    pos=np.asarray(self.nom["pos"]) + x[10:13])

    def tip_error(self, x) -> np.ndarray:
        """Fixed fingertip in the picture: model minus seen (px)."""
        c = self.cam(x)
        P = CV_TO_MJ @ c["R"].T @ (self.tip - c["pos"])
        u = P[:2] / P[2]
        k = 1 + c["dist"][0] * (u @ u) + c["dist"][1] * (u @ u) ** 2
        return np.array([c["fx"] * u[0] * k + c["cx"], c["fy"] * u[1] * k + c["cy"]]) - np.asarray(self.tip_px, float)

    def touch_errors(self, x) -> np.ndarray:
        """Fingertip minus touched point (mm) for every touch, the height above the table last."""
        b = self.base0 + x[:4]
        c, s = math.cos(b[2] + x[20]), math.sin(b[2] + x[20])
        out = []
        for q, d in zip(*self.touches):
            p, R = self.ik.fk(np.asarray(q, float)[:5] + np.r_[0.0, x[4:7], 0.0])
            t = p + R @ self.tip
            out.append([b[0] + x[18] + c * t[0] - s * t[1] - d[0], b[1] + x[19] + s * t[0] + c * t[1] - d[1], t[2] + b[3]])
        return 1000 * np.array(out)

    def pixels(self, x, q, B) -> np.ndarray:
        c, b = self.cam(x), self.base0 + x[:4]
        p, R = self.ik.fk(np.asarray(q, float)[:5] + np.r_[0.0, x[4:7], 0.0])
        cy, sy = math.cos(b[2]), math.sin(b[2])
        Rb = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Rc = Rb @ R @ c["R"]
        pc = Rb @ (p + R @ c["pos"]) + [b[0], b[1], b[3]]
        P = (np.c_[B[:, 0], B[:, 1] + self.board_y, np.zeros(len(B))] - pc) @ Rc @ CV_TO_MJ
        z = np.maximum(P[:, 2], 1e-3)
        u, v = P[:, 0] / z, P[:, 1] / z
        r2 = np.minimum(u * u + v * v, 4.0)
        k = 1 + c["dist"][0] * r2 + c["dist"][1] * r2 * r2
        return np.c_[c["fx"] * u * k + c["cx"], c["fy"] * v * k + c["cy"]]

    def errors(self, x, views) -> list[np.ndarray]:
        return [self.pixels(x, q, B) - uv for q, B, uv in views]

    def run(self, views, x0=None):
        tied = self.tip_px is not None
        prior = np.r_[self.PRIOR, 0.03, 0.03, 0.1]
        if tied:
            prior[3] = 0.001                          # runs take the base to stand on the table: the joint zeros must fit that
        w = [1 / (4 * math.sqrt(len(v[2]) / 4)) if tied else 1.0 for v in views]        # play in the joints moves whole pictures

        def f(x):
            r = [np.concatenate([(e * k).ravel() for e, k in zip(self.errors(x, views), w)]), x / prior]
            if tied:
                r.append(self.tip_error(x) / 0.3)
            if tied and self.touches is not None:
                r.append(self.touch_errors(x).ravel() / 3)
            return np.concatenate(r)
        best = None
        for yaw in ((0.0, math.pi) if x0 is None else (0.0,)):                # the board may lie the wrong way round
            s = np.zeros(21) if x0 is None else x0.copy()
            if yaw:
                s[:3] = np.r_[-2 * self.base0[:2], yaw]
            r = least_squares(f, s, loss="soft_l1", f_scale=1.0 if tied else 2.0, x_scale=np.r_[self.PRIOR, 0.01, 0.01, 0.05], max_nfev=80)
            if best is None or r.cost < best.cost:
                best = r
        return best.x


def solve(ik, views, nominal, size, base0, board_y=0.0, tip_px=None, touches=None) -> dict:
    """Fit on most pictures, test on the others, then fit on all."""
    if len(views) < MIN_PICTURES or sum(len(v[2]) for v in views) < MIN_POINTS:
        return dict(name="base", method="board", ok=False, residuals=dict(pictures=len(views)), values={},
                    error=f"only {len(views)} pictures show enough of the board (need {MIN_PICTURES} with {MIN_POINTS // 4} markers in all): light, focus of the wrist camera, or board place")
    fit = Fit(ik, nominal, size[0], size[1], base0, board_y, tip_px, touches)
    rms = lambda E: float(np.sqrt(np.mean(np.sum(np.concatenate(E) ** 2, 1)))) * 640 / size[0]
    test = list(range(2, len(views), max(2, len(views) // N_TEST)))[:N_TEST]
    train = [v for k, v in enumerate(views) if k not in test]
    x = fit.run(train)
    held = rms(fit.errors(x, [views[k] for k in test]))
    xa = fit.run(views, x)
    E = fit.errors(xa, views)
    r, zeros = rms(E), np.degrees(xa[4:7])
    b, moved = fit.base0 + xa[:4], 1000 * float(np.linalg.norm(xa[:2] - x[:2]))
    yaw = (b[2] + math.pi) % (2 * math.pi) - math.pi
    cam = fit.cam(xa)
    mm = 1000 * DISTANCE / (cam["fx"] * 640 / size[0])
    error = ""
    if abs(yaw) > math.radians(60):
        error = "the board lies the wrong way round: turn it so that its TITLE edge is nearest to the arm, then repeat"
    elif r * mm > MAX_RMS_MM or held * mm > MAX_TEST_MM or moved > MAX_BASE_CHANGE_MM:
        error = f"model and pictures do not agree (fit {r * mm:.1f} mm, unseen pictures {held * mm:.1f} mm, base {moved:.1f} mm): did the board, the base or the camera move?"
    elif np.abs(zeros).max() > MAX_ZERO_DEG:
        error = "a joint zero is more than 25 deg off: run lerobot-calibrate again"
    extra = {}
    if touches is not None and tip_px is not None:
        e = fit.touch_errors(xa)
        extra = dict(touch_side_mm=float(np.sqrt((e[:, :2] ** 2).sum(1).mean())), touch_height_mm=float(e[:, 2].mean()))
        if abs(extra["touch_height_mm"]) > 6 or extra["touch_side_mm"] > 5:
            error = error or "pictures and touches do not agree: repeat the touches"
    return dict(name="base", method="board", ok=not error, error=error, base=[float(b[0]), float(b[1]), float(yaw)], zeros_deg=zeros.tolist(),
                cam={k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in cam.items()},
                residuals=dict(rms_mm=float(r * mm), unseen_mm=float(held * mm), rms_px=r, unseen_px=held, pictures=len(views), points=int(sum(len(v[2]) for v in views)), base_change_mm=moved, **extra),
                values=dict(x=float(b[0]), y=float(b[1]), yaw_deg=math.degrees(yaw), base_height_mm=1000 * float(b[3]), lift_zero_deg=float(zeros[0]),
                            elbow_zero_deg=float(zeros[1]), wrist_zero_deg=float(zeros[2]), mount_turn_deg=float(np.degrees(np.linalg.norm(xa[7:10]))),
                            mount_shift_mm=1000 * float(np.linalg.norm(xa[10:13])), focal_change_pct=100 * float(xa[13])))


def wrist_mount_result(res: dict, w: int = 320, h: int = 240) -> dict:
    """The wrist camera part in the format of ``hw_calibrate.py wrist`` (picture size that perception works on)."""
    c = res["cam"]
    s = w / c["w"]
    return dict(name="wrist_mount", ok=True, method="board", R=c["R"], pos=c["pos"], fx=c["fx"] * s, cx=(c["cx"] + 0.5) * s - 0.5,
                cy=(c["cy"] + 0.5) * s - 0.5, w=w, h=h, dist=c["dist"], residuals=dict(rms_px=res["residuals"]["rms_px"] * s),
                values=dict(tilt_deg=res["values"]["mount_turn_deg"], shift_mm=res["values"]["mount_shift_mm"]))


# ---------------------------------------------------------------------- poses and paths
def tip_z(ik, q) -> float:
    p, R = ik.fk(np.asarray(q)[:5])
    return float(p[2] - R[2, 1] * SPEC.tip_below_site)


def visible(p: np.ndarray, m: int = 35) -> bool:
    """Marker corners (640 x 480) well inside the picture and not behind the fingers (bottom middle)?"""
    inside = p[:, 0].min() > m and p[:, 0].max() < 640 - m and p[:, 1].min() > m and p[:, 1].max() < 480 - m
    return bool(inside and not (p[:, 1].max() > 310 and p[:, 0].max() > 170 and p[:, 0].min() < 480))


def real_lens(nominal: dict, spec: dict) -> dict:
    """The nominal mount with the lens measured on this camera (calib/cameras.yaml wrist: f_640, k1), if there is one."""
    if not spec.get("f_640"):
        return nominal
    f = float(spec["f_640"]) * nominal["w"] / 640
    return dict(nominal, fx=f, fy=f, dist=np.array([float(spec.get("k1", 0.0)), 0, 0, 0, 0]))


class Planner:
    def __init__(self, ik, guard, safety, nominal: dict, base, board_y: float = 0.0):
        self.ik, self.guard, self.safety = ik, guard, safety
        self.fit = Fit(ik, nominal, 640, 480, base, board_y)
        self.lim = np.asarray(safety.cfg.limits_rad) + np.radians([4, -4])         # the joint zeros are not exact yet

    def allowed(self, q) -> bool:
        """A pose to stop at. On the way, a start a little outside the soft joint limits is fine: every goal lies inside."""
        return bool(np.all(q[:5] >= self.lim[:5, 0]) and np.all(q[:5] <= self.lim[:5, 1]) and self.clear(q))

    def clear(self, q) -> bool:
        return bool(tip_z(self.ik, q) >= CLEAR_Z - 0.01
                    and self.safety.geofence(q) is None and (self.guard is None or self.guard.mm(q, 0.02) >= CAM_CLEAR_MM))

    def path_ok(self, a, b) -> bool:
        n = max(2, int(np.abs(b - a).max() / 0.06))
        return self.allowed(b) and all(self.clear(a + (b - a) * k / n) for k in range(n + 1))

    def candidates(self, jaw: float) -> list[np.ndarray]:
        out, bx, by, yaw = [], *self.fit.base0[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        g = aruco_board().getObjPoints()
        off = aruco_board_offset()
        M = [np.c_[np.asarray(m).reshape(-1, 3)[:, 0] - off[0], -(np.asarray(m).reshape(-1, 3)[:, 1] - off[1])] for m in g]
        for x in (-0.05, 0.0, 0.05):
            for y in (0.11, 0.07, 0.03, -0.01, -0.05):
                for z in (0.11, 0.15, 0.19, 0.23, 0.27):
                    d = np.array([x - bx, y + self.fit.board_y - by])
                    t = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], z])
                    q0 = self.ik.solve_robust(t, self.ik.natural_yaw(t[:2]), None)[0]
                    for lean in (-35, -20, -5, 10):
                        L = q0[1:4].sum() + math.radians(lean)
                        q1 = least_squares(lambda q: np.r_[100 * (self.ik.fk(q)[0] - t), 0.5 * (q[1:4].sum() - L), q[4] - q0[4]],
                                           np.clip(q0, self.lim[:5, 0] + 1e-6, self.lim[:5, 1] - 1e-6), bounds=(self.lim[:5, 0], self.lim[:5, 1])).x
                        for roll in (-50, -25, 0, 25, 50):
                            q = np.r_[q1, jaw]
                            q[4] += math.radians(roll)
                            if not self.allowed(q):
                                continue
                            px = [self.fit.pixels(np.zeros(18), q, m) for m in M]
                            seen = sum(visible(p) for p in px)
                            if seen >= 3:
                                out.append(q)
        return out

    def plan(self, start: np.ndarray, n: int = N_POSES) -> list[np.ndarray]:
        """``n`` very different poses, ordered as a short tour of checked straight joint paths from ``start``."""
        C = self.candidates(float(start[5]))
        if len(C) < n:
            raise RuntimeError(f"only {len(C)} safe poses see the board: is it taped in front of the arm, its centre about 22 cm from the base axis?")
        A = np.array(C)[:, :5]
        pick = [int(np.argmin(np.abs(A - start[:5]).max(1)))]
        while len(pick) < n:
            pick.append(int(np.argmax(np.min([np.linalg.norm(A - A[k], axis=1) for k in pick], axis=0))))
        left, tour, q = [C[k] for k in pick], [], np.asarray(start, float)
        while left:
            left.sort(key=lambda p: np.abs(p - q).max())
            k = next((k for k, p in enumerate(left) if self.path_ok(q, p)), None)
            if k is None:
                break
            q = left.pop(k)
            tour.append(q)
        if len(tour) < 18:
            raise RuntimeError(f"only {len(tour)} poses can be reached safely from here: hold the arm over the middle of the board and start again")
        return tour


# ---------------------------------------------------------------------- motion
def drive(robot, safety, goal, stop=lambda: False, dt: float = 0.05, settle: int = 12) -> None:
    """Straight joint path to ``goal``, a small step per tick. Raises :class:`Stopped` with the arm holding still."""
    start = safety.last_cmd.copy()
    n, lag = max(1, int(math.ceil(np.abs(goal - start).max() / STEP_RAD))), 0
    for k in range(1, n + settle + 1):
        st = robot.read_state()
        why = safety.monitor(st)
        lag = lag + 1 if np.degrees(np.abs(st.q[:5] - safety.last_cmd[:5]).max()) > 9 else 0      # one bad reading does not count
        if stop():
            why = ["key pressed"]
        elif getattr(robot, "errors", 0) > drive.errors0 + 5:
            why = ["motor bus errors"]
        elif lag >= 3:
            why = [f"{SPEC.name} joint {int(np.abs(st.q[:5] - safety.last_cmd[:5]).argmax()) + 1} does not follow (blocked?)"]
        if not why:
            _, ev = safety.command(start + (goal - start) * min(1.0, k / n), st)
            why = [e for e in ev if e.startswith("geofence") or e == "planner_fault"]
        if why or safety.state != "ok":
            if safety.state == "ok":
                safety.enter_hold(st)
            raise Stopped(", ".join(why) or safety.state)
        robot.wait_tick(dt)


drive.errors0 = 0


def look(robot, safety, picture, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Joint angles and averaged picture of the standing arm."""
    Q, P = [], []
    for _ in range(n):
        Q.append(robot.read_state().q.copy())
        P.append(picture().astype(np.float32))
        safety.command(safety.last_cmd, robot.read_state())                 # keeps the watchdog fed while the arm stands
        robot.wait_tick(0.05)
    return np.median(Q, 0), np.mean(P, 0).round().astype(np.uint8)


def tour(robot, safety, poses, picture, stop=lambda: False, say=print, save: Path | None = None, views: list | None = None) -> list:
    views = [] if views is None else views
    drive.errors0 = getattr(robot, "errors", 0)
    for k, q in enumerate(poses):
        drive(robot, safety, q, stop)
        q_seen, rgb = look(robot, safety, picture)
        safety.command(safety.last_cmd, robot.read_state())
        B, uv = board_points(rgb)
        good = len(B) >= 8
        if good:
            views.append((q_seen, B, uv))
        if save is not None:
            cv2.imwrite(str(save / f"{k:02d}.png"), rgb[..., ::-1])
        say(f"  pose {k + 1}/{len(poses)}: {len(B) // 4} markers{'' if good else ' (not used)'}")
    return views


# ---------------------------------------------------------------------- real arm
def _keep(out: Path, robot, rid: str, base, views) -> None:
    """The measurements of the last run, also of one that was stopped."""
    from visor.hw.touch import lerobot_offsets
    if views:
        (out / "board_last.json").write_text(json.dumps(dict(
            time=time.strftime("%Y-%m-%d %H:%M:%S"), size=[640, 480], base0=list(base), homing_offset=lerobot_offsets(rid),
            offset_deg=np.degrees(robot.jm.offset_rad).tolist(), views=[[np.asarray(a).tolist() for a in v] for v in views])), encoding="utf-8")


def finish(out: Path, rid: str) -> dict:
    """Solve from the recorded measurements (board_last.json, the fingertip in calib/cameras.yaml, touch_last.json). No motion."""
    from visor.control.ik import IKSolver
    from visor.hw.arm_reader import camera_opposite
    from visor.hw.joint_map import JointMap
    from visor.hw.touch import lerobot_offsets, save_zeros
    from visor.sim.scene import Scene
    d = json.loads((out / "board_last.json").read_text(encoding="utf-8"))
    if d["homing_offset"] != lerobot_offsets(rid):
        raise RuntimeError("the arm was calibrated again since: run the board step again")
    views = [tuple(np.array(a, float) for a in v) for v in d["views"]]
    p = out / "cameras.yaml"
    spec = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("wrist", {}) if p.exists() else {}
    sc = Scene()
    sc.set_camera_side(camera_opposite())
    p, touches = out / "touch_last.json", None
    t = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if t.get("homing_offset") == d["homing_offset"] and "points_m" in t:
        Q = np.radians(np.array(t["q_deg"])[:, :5] + np.array(d["offset_deg"]) - np.array(t["offset_deg"]))
        touches = (Q, np.array([t["points_m"][i] for i, _ in t["plan"]]))
    res = solve(IKSolver(), views, real_lens(sc.wrist_mount(), spec), d["size"], d["base0"], tip_px=spec.get("tip_640"), touches=touches)
    res["measured_with"] = d["homing_offset"]
    if res["ok"]:
        jm = JointMap.load()
        jm.offset_rad = np.radians(np.array(d["offset_deg"], float))
        save_zeros(jm, res["zeros_deg"], rid, Path("calib/joint_map.yaml"), "board calibration (wrist camera, fingertip, touches)")
    return res


def run_real(cfg: dict) -> dict:
    """The whole step on the real arm. The operator holds the arm over the board, types MOVE, lets go and watches."""
    import msvcrt
    from visor.control.ik import IKSolver
    from visor.hw.arm_reader import camera_opposite
    from visor.hw.camera_guard import CameraClearance
    from visor.hw.factory import open_usb_camera
    from visor.hw.arm_reader import find_port
    from visor.hw.robot import SO101Robot
    from visor.hw.safety_real import RealSafety
    from visor.hw.touch import _rough
    from visor.sim.scene import Scene
    hw = cfg.get("hw", {})
    out, rid = Path(hw.get("calib_dir", "calib")), hw.get("robot_id", "visor_so101")
    base, zeros = _rough(out, rid)
    ik, sc = IKSolver(), Scene()
    sc.set_camera_side(camera_opposite())
    lens = out / "cameras.yaml"
    nominal = real_lens(sc.wrist_mount(), (yaml.safe_load(lens.read_text(encoding="utf-8")) or {}).get("wrist", {}) if lens.exists() else {})
    cam = open_usb_camera(cfg, "wrist")
    cam.out_size = None                                                      # the full 640 x 480 picture
    robot = SO101Robot(find_port(hw.get("port")), rid)
    saved_zero = robot.jm.offset_rad.copy()
    robot.jm.offset_rad = saved_zero + np.radians(np.r_[0.0, zeros, 0.0])          # rough zeros: enough for safe heights
    save = out / "board_view"
    save.mkdir(parents=True, exist_ok=True)
    powered, views, safety = False, [], None
    try:
        cam.connect()
        print("\nBOARD CALIBRATION: THE ARM MOVES BY ITSELF, slowly, 5 to 20 cm above the board, for about two minutes.\n"
              "  - board taped where it was, title edge nearest to the arm; base clamped; cubes, cables and hands away from the board\n"
              "  - one hand at the power switch of the servo supply. ANY KEY makes the arm stop and hold still\n"
              "  - now HOLD the arm over the middle of the board: gripper down, about 10 cm above it, camera towards the arm, jaw closed\n")
        if input("Type MOVE while you hold it there: ").strip() != "MOVE":
            raise RuntimeError("confirmation not given, nothing moved")
        robot.connect()
        safety = RealSafety(robot, ik, slow=False, max_speed=0.6)
        guard = safety.camera_guard = CameraClearance() if camera_opposite() else None
        planner = Planner(ik, guard, safety, nominal, base)
        q = robot.read_state().q.copy()
        if not planner.clear(q):
            raise RuntimeError(f"start pose not suitable (fingertip about {100 * tip_z(ik, q):.0f} cm above the table, needs 5 or more; "
                               "camera towards the arm). Nothing moved.")
        rgb = cam.read().rgb
        seen = len(board_points(rgb)[0]) // 4
        cv2.imwrite(str(save / "start.png"), rgb[..., ::-1])
        print(f"the wrist camera sees {seen} markers")
        if seen < 3:
            raise RuntimeError("the wrist camera must see at least 3 markers from the start pose. Nothing moved (picture: calib/board_view/start.png).")
        print("planning, about 15 seconds: keep holding the arm still ...")
        poses = planner.plan(q)
        q2 = robot.read_state().q.copy()
        if not planner.path_ok(q2, poses[0]):
            raise RuntimeError("the arm was moved too far while planning. Nothing moved, start again.")
        safety.connect()                                                     # motors hold the present pose
        powered = True

        def hold_until_enter(text):
            while msvcrt.kbhit():
                msvcrt.getwch()
            print(text, end="", flush=True)
            while True:
                if msvcrt.kbhit():
                    k = msvcrt.getwch()
                    if k == "\r":
                        print()
                        return True
                    if k in "qQ\x1b":
                        print()
                        return False
                st = robot.read_state()
                safety.monitor(st)
                if safety.state != "ok":
                    raise Stopped(safety.state)
                safety.command(safety.last_cmd, st)
                robot.wait_tick(0.05)
        if not hold_until_enter("The motors hold the arm. Let go slowly, step back, then press ENTER to start (q = quit): "):
            raise Stopped("not started")
        tour(robot, safety, poses, lambda: cam.read().rgb, stop=lambda: bool(msvcrt.kbhit()), save=save, views=views)
        print("pictures done, the arm holds still.")
    except KeyboardInterrupt:
        raise RuntimeError("stopped by the keyboard") from None
    except Stopped as e:
        raise RuntimeError(f"stopped: {e}") from None
    finally:
        try:
            if powered:
                while msvcrt.kbhit():
                    msvcrt.getwch()
                off = safety.state in ("stopped", "estop")
                input("\nThe safety stop has switched the motors OFF, the arm is limp. Press ENTER: " if off else
                      "\nHOLD THE ARM with your hand, then press ENTER: the motors let go: ")
        finally:
            if robot.robot is not None:
                robot.torque_off()
                robot.disconnect()
            cam.disconnect()
            _keep(out, robot, rid, base, views)
    return finish(out, rid)


# ---------------------------------------------------------------------- rehearsal
def simulate(seed: int = 0, say=lambda s: None) -> dict:
    """:func:`_simulate` with the lens that was measured on the real wrist camera (50 degrees wide, not 102)."""
    from dataclasses import replace

    import visor.cameras as vc
    real = vc.load_specs

    def specs(path=None):
        s = real(path)
        return dict(s, wrist=replace(s["wrist"], w=640, h=480, f=684.0, k1=-0.39, margin=1.35))
    vc.load_specs = specs
    try:
        return _simulate(seed, say)
    finally:
        vc.load_specs = real


def _simulate(seed: int, say) -> dict:
    """The same poses, motion, safety layer, pictures and fit on the Mock arm with hidden errors, scored against the truth."""
    from visor.hw.calibrate import MockOperator
    from visor.hw.camera_guard import CameraClearance
    from visor.hw.factory import make_mock_backend
    from visor.hw.mock_world import Gaps, MockWorld
    from visor.sim.scene import Scene
    rng = np.random.default_rng(seed)
    g = Gaps.random(rng, 1.0)
    g.joint_offset_rad = np.radians(np.r_[0, rng.uniform(-4, 4, 3), 0, 0]).tolist()
    sc = Scene()
    sc.set_camera_side(True)
    be = make_mock_backend(seed=seed, with_depth=False, cam_params="nominal", world=MockWorld(g, sc, seed=seed), wrist=True, wrist_cam="nominal")
    op = MockOperator(be.world, seed)
    op.place_table_board()
    twin = Scene()
    twin.set_camera_side(True)
    board_y = 0.04
    base = np.array([0.0, 0.22, 0.0]) + np.r_[rng.uniform(-.008, .008, 2), rng.uniform(-.03, .03)]
    s, robot = be.safety, be.robot
    s.camera_guard = CameraClearance()
    q0 = np.r_[twin.ik.solve_robust(np.array([0.0, -0.18, 0.13]), 0.0, None)[0], SPEC.jaw_closed]
    sc.d.qpos[:6] = q0
    be.world._applied[:] = q0
    be.world._queue.clear()
    s.reset(robot.read_state().q)
    robot.send_joint_targets(s.last_cmd)
    p = Planner(twin.ik, s.camera_guard, s, twin.wrist_mount(), base, board_y)
    poses = p.plan(s.last_cmd)
    views = tour(robot, s, poses, lambda: be.wrist.read().rgb, say=say)
    res = solve(twin.ik, views, twin.wrist_mount(), (be.wrist.w, be.wrist.h), base, board_y)
    if "base" in res:
        z = -np.degrees(np.asarray(g.joint_offset_rad)[1:4])
        res["truth_check"] = dict(base_err_mm=1000 * math.hypot(res["base"][0], res["base"][1] - 0.22), yaw_err_deg=abs(math.degrees(res["base"][2])),
                                  zero_err_deg=float(np.abs(np.asarray(res["zeros_deg"]) - z).max()))
        tips = lambda dz: np.array([twin.ik.fk(v[0][:5] + np.r_[0, np.radians(dz), 0])[0] for v in views])
        res["truth_check"]["grasp_point_err_mm"] = 1000 * float(np.linalg.norm(tips(res["zeros_deg"]) - tips(z), axis=1).mean())
    return res
