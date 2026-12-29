"""Calibration routines (Stage 4). Each one works on the Mock rig and on the real camera/arm.

  intrinsics  checkerboard views            -> camera.yaml   (fx, fy, cx, cy, distortion, RMS reprojection)
  table       ArUco board flat on the table -> table.yaml    (camera pose in the table frame + table plane)
  base        wrist-marker wiggle           -> base_pose.json (robot base x, y, yaw in the table frame; residuals)
  joints      marker at ~12 safe poses      -> joints.json    (FK-vs-camera error; fitted encoder offsets; < 5 mm gate)
  colors      each cube / bin shown         -> colors.yaml    (per-colour chroma statistics under current lighting)

RGB only (the real USB camera has no depth): base and joint calibration fit by REPROJECTION — the unknown base pose
(and joint offsets) are chosen so the forward-kinematics marker positions project onto the detected marker pixels.
The "operator" places targets: :class:`MockOperator` moves hidden boards/cubes in the Mock world (and knows the
truth, used only to score the result), :class:`HumanOperator` prompts a person.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares

from visor.hw.calib_targets import CHECKER, aruco_board, aruco_board_offset, aruco_dictionary, checker_object_points
from visor.robot_spec import SPEC

CV_TO_MJ = np.diag([1.0, -1.0, -1.0])    # OpenCV camera axes (x right, y down, z forward) -> MuJoCo (y up, -z forward)
SIM_BOARD_HALF_T = 0.0015                # simulated board half thickness (top face above its centre)


# ---------------------------------------------------------------------- camera model helpers
def cam_dict(K: np.ndarray, w: int, h: int, R_wc_mj: np.ndarray, pos: np.ndarray, dist=None) -> dict:
    """Camera parameters in the format of :class:`StateEstimator` (MuJoCo camera convention)."""
    return dict(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), w=int(w), h=int(h),
                R=np.asarray(R_wc_mj, float), pos=np.asarray(pos, float), px_offset=0.0,   # OpenCV pixel centres
                dist=None if dist is None else np.asarray(dist, float).ravel())


def project(cam: dict, pw: np.ndarray) -> np.ndarray:
    """World points (N,3) -> pixels (N,2) (pinhole, MuJoCo camera convention; distortion ignored = undistorted px)."""
    pc = (np.atleast_2d(pw) - cam["pos"]) @ cam["R"]
    u = cam["fx"] * pc[:, 0] / -pc[:, 2] + cam["cx"]
    v = -cam["fy"] * pc[:, 1] / -pc[:, 2] + cam["cy"]
    return np.c_[u, v]


def ray_plane(cam: dict, uv, z: float) -> np.ndarray:
    """Back-project a pixel onto the horizontal plane at height z (world frame)."""
    d_c = np.array([(uv[0] - cam["cx"]) / cam["fx"], -(uv[1] - cam["cy"]) / cam["fy"], -1.0])
    d_w = cam["R"] @ d_c
    t = (z - cam["pos"][2]) / d_w[2]
    return cam["pos"] + t * d_w


def magenta_pixel(rgb: np.ndarray, min_px: int = 12) -> np.ndarray | None:
    """Pixel centroid of the largest magenta blob (wrist marker), or None."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (140, 90, 70), (170, 255, 255))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_px:
        return None
    return cent[k].astype(float)


def base_to_world(base, p) -> np.ndarray:
    bx, by, yaw = base
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.atleast_2d(p)
    return np.c_[bx + c * p[:, 0] - s * p[:, 1], by + s * p[:, 0] + c * p[:, 1], p[:, 2]]


# ---------------------------------------------------------------------- operators
class HumanOperator:
    """Prompts a person (real hardware)."""
    shots: Path | None = None          # where the checkerboard pictures go; set = every shot is checked at once

    def say(self, msg: str) -> None:
        input(f"\n>>> {msg}\n    press ENTER when done ")

    def place_checker(self, k: int, n: int) -> None:
        self.say(f"[{k + 1}/{n}] hold the checkerboard still in a NEW pose (tilt up to ~35 deg, cover all image areas)")

    def place_table_board(self) -> None:
        self.say("tape the ArUco board flat on the table: board centre = table origin, long side = table x")

    def remove_boards(self) -> None:
        self.say("remove the boards from the table")

    def place_checker_wrist(self, k: int, n: int) -> None:
        self.say(f"[{k + 1}/{n}] hold the checkerboard 12-25 cm in front of the WRIST camera in a new pose (tilt up to 35 deg)")

    def hold_cube(self, k: int = 0) -> None:
        self.say(f"clear the table, then put a cube between the fingers, flush with the fingertips ({['red', 'green', 'blue'][k % 3]}), and close the gripper on it by hand")

    def release_cube(self) -> None:
        self.say("take the cube out of the gripper")

    def show_empty(self) -> bool:
        self.say("clear the table completely (no boards, cubes or bins; arm folded back)")
        return True

    def show_color(self, name: str) -> None:
        self.say(f"put {name} on the table, all together, at least 5 cm apart and fully in the picture; hands away")

    truth = None


class MockOperator:
    """Places targets in the hidden Mock world; ``truth`` holds what the calibration should recover (scoring only)."""

    def __init__(self, world, seed: int = 0):
        self.world = world
        self.rng = np.random.default_rng(seed)
        self.truth: dict = {}

    def _mocap(self, body: str, pos, quat=(1, 0, 0, 0)) -> None:
        m, d = self.world.scene.m, self.world.scene.d
        mid = m.body(body).mocapid[0]
        d.mocap_pos[mid] = pos
        d.mocap_quat[mid] = quat
        mujoco.mj_forward(m, d)

    def say(self, msg: str) -> None:
        pass

    def place_checker(self, k: int, n: int) -> None:
        r = self.rng
        eul = np.radians([r.uniform(-35, 35), r.uniform(-35, 35), r.uniform(-180, 180)])
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, eul, "xyz")
        if self.world.scene.webcam:                     # v4 webcam: 71 x 40 cm on the table, centred on y = 0.06
            z = r.uniform(0.05, 0.30)
            k = (0.78 - z) / 0.78
            self._mocap("calib_checker", [k * r.uniform(-0.24, 0.24), 0.06 + k * r.uniform(-0.10, 0.10), z], q)
            return
        self._mocap("calib_checker", [r.uniform(-0.08, 0.08), r.uniform(-0.12, 0.06), r.uniform(0.10, 0.30)], q)

    def place_table_board(self) -> None:
        # the operator clears the table, then tapes the board: centre = table origin (Mock world origin), long side = x
        self._clear_table()
        self._mocap("calib_checker", [0, 0, -1])
        y = 0.04 if self.world.scene.webcam else 0.0                 # v4: the board must lie inside the picture
        self._mocap("calib_aruco", [0.0, y, SIM_BOARD_HALF_T])        # resting on the table

    def remove_boards(self) -> None:
        self._mocap("calib_checker", [0, 0, -1])
        self._mocap("calib_aruco", [0.6, 0, -1])
        self._restore_table()

    def _clear_table(self) -> None:
        """Move cubes and bins off the table (remembered, restored by :meth:`remove_boards`)."""
        sc = self.world.scene
        m, d = sc.m, sc.d
        if getattr(self, "_saved", None) is None:
            self._saved = dict(qpos=d.qpos.copy(), bins=[m.body_pos[b].copy() for b in sc.bin_bids])
        for k, b in enumerate(sc.bin_bids):
            m.body_pos[b] = [1.5 + 0.2 * k, 1.5, 0.0]
        for i, a in enumerate(sc.cube_qadr):
            d.qpos[a:a + 3] = [1.5 + 0.1 * i, -1.5, 0.0125]
        mujoco.mj_forward(m, d)

    def _restore_table(self) -> None:
        sv = getattr(self, "_saved", None)
        if sv is None:
            return
        sc = self.world.scene
        m, d = sc.m, sc.d
        for b, p in zip(sc.bin_bids, sv["bins"]):
            m.body_pos[b] = p
        for a in sc.cube_qadr:
            d.qpos[a:a + 7] = sv["qpos"][a:a + 7]
        mujoco.mj_forward(m, d)
        self._saved = None

    def show_empty(self) -> bool:
        return False                                       # the Mock table holds nothing but the coloured objects

    def show_color(self, name: str) -> None:
        pass

    # ---- wrist camera (v4)
    def wrist_pose(self) -> None:
        """The arm stands above the empty middle of the table while the wrist camera is calibrated."""
        sc = self.world.scene
        q, _, _ = sc.ik.solve_robust(np.array([0.0, -0.17, 0.14]), 0.0, None)
        sc.d.qpos[:6] = np.r_[q, SPEC.jaw_open]
        sc.d.qvel[:6] = 0
        mujoco.mj_forward(sc.m, sc.d)

    def place_checker_wrist(self, k: int, n: int) -> None:
        sc, r = self.world.scene, self.rng
        c = sc.m.camera("wrist_cam").id
        R, p = sc.d.cam_xmat[c].reshape(3, 3), sc.d.cam_xpos[c]
        z = r.uniform(0.13, 0.24)
        loc = np.array([z * r.uniform(-0.45, 0.45), z * r.uniform(-0.1, 0.45), -z])     # in front of the lens, clear of the fingers
        q, e, out = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        mujoco.mju_euler2Quat(e, np.radians([r.uniform(-35, 35), r.uniform(-35, 35), r.uniform(-40, 40)]), "xyz")
        mujoco.mju_mulQuat(out, q, e)
        self._mocap("calib_checker", p + R @ loc, out)

    def hold_cube(self, k: int = 0) -> None:
        """A cube between the closed fingers, as well as a person (or the gripper itself) centres it."""
        from visor.perception.wrist_estimator import HELD_LOCAL, SITE_TO_JAW
        sc, r = self.world.scene, self.rng
        d = sc.d
        self._clear_table()
        if getattr(self, "_hq", None) is None:
            self._hq = d.qpos.copy()
        d.qpos[5] = 0.10
        mujoco.mj_kinematics(sc.m, d)
        s = sc.site_grasp
        R = d.site_xmat[s].reshape(3, 3) @ SITE_TO_JAW
        a = sc.cube_qadr[k % 3]
        for i in range(3):
            d.qpos[sc.cube_qadr[i]:sc.cube_qadr[i] + 3] = [1.5, -1.5 + 0.1 * i, 0.0125]
        d.qpos[a:a + 3] = d.site_xpos[s] + R @ (HELD_LOCAL + r.normal(0, 0.0005, 3))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        d.qpos[a + 3:a + 7] = q
        mujoco.mj_forward(sc.m, d)

    def release_cube(self) -> None:
        if getattr(self, "_hq", None) is not None:
            self.world.scene.d.qpos[:] = self._hq
            mujoco.mj_forward(self.world.scene.m, self.world.scene.d)
            self._hq = None
        self._restore_table()

    def hidden_camera(self) -> dict:
        """The TRUE camera of the Mock world (for scoring the calibration only)."""
        sc = self.world.scene
        m, d = sc.m, sc.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        cid = m.camera("overhead").id
        if sc.webcam:                                   # v4: lens model; a wrong field of view scales the focal length
            s = sc.specs["overhead"]
            f = s.f * math.tan(math.radians(s.fovy_render) / 2) / math.tan(math.radians(m.cam_fovy[cid]) / 2)
            return dict(fx=f, fy=f, cx=s.w / 2 - 0.5, cy=s.h / 2 - 0.5, pos=d.cam_xpos[cid].copy(), w=s.w, h=s.h,
                        R=d.cam_xmat[cid].reshape(3, 3).copy(), px_offset=0.0, dist=np.array([s.k1, 0, 0, 0, 0.0]))
        h, w = 480, 640
        f = 0.5 * h / math.tan(math.radians(m.cam_fovy[cid]) / 2)
        # OpenCV pixel convention (pixel centres at integer coordinates; MuJoCo renders pixel i centred at i + 0.5)
        return dict(fx=f, fy=f, cx=w / 2 - 0.5, cy=h / 2 - 0.5, pos=d.cam_xpos[cid].copy(),
                    R=d.cam_xmat[cid].reshape(3, 3).copy(), w=w, h=h, px_offset=0.0)


# ---------------------------------------------------------------------- sub-commands
def grab(camera, n: int = 1) -> np.ndarray:
    """Average of n frames (reduces noise; the scene is static)."""
    frames = [camera.read().rgb.astype(np.float32) for _ in range(n)]
    return np.clip(np.mean(frames, 0), 0, 255).astype(np.uint8)


def checker_shot(camera, objp, frames: int = 4) -> tuple[np.ndarray | None, str, np.ndarray]:
    """One checked picture of a hand-held checkerboard: (corners or None, what to tell the operator, the picture).
    A board that moves or is bent is refused at once: either spoils the lens calibration."""
    C, rgb = [], None
    for k in range(frames):
        if k:
            time.sleep(0.12)
        rgb = camera.read().rgb
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ok, c = cv2.findChessboardCornersSB(g, CHECKER["inner"], flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
        if not ok:                                    # it wants a wide white rim, which is missing near the edge of the picture
            ok, c = cv2.findChessboardCorners(g, CHECKER["inner"], flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
        if not ok:
            return None, "the whole pattern is not visible (cut off, covered by a finger, shiny, or tilted too far)", rgb
        c = c.reshape(-1, 2)
        C.append(c if not C or np.linalg.norm(c - C[0], axis=1).mean() <= np.linalg.norm(c[::-1] - C[0], axis=1).mean() else c[::-1])
    moved = float(np.linalg.norm(np.ptp(C, axis=0), axis=1).max())
    if moved > 8:                                     # normal trembling is 1-5 px; only one picture is used, so it does no harm
        return None, f"the board moved ({moved:.1f} px): rest your elbows on the table and hold it still a moment longer", rgb
    c = np.asarray(C[-1], np.float32)
    H, _ = cv2.findHomography(objp[:, :2], c)
    bent = float(np.sqrt(np.mean(np.sum((cv2.perspectiveTransform(objp[None, :, :2].astype(np.float32), H)[0] - c) ** 2, 1))))
    if bent > 0.7:
        return None, f"the board is not flat ({bent:.2f} px, limit 0.70): stick it to something stiff", rgb
    return c.reshape(-1, 1, 2), f"good (moved {moved:.1f} px, flat to {bent:.2f} px)", rgb


def cal_intrinsics(camera, op, n_views: int = 15, max_tries: int = 80) -> dict:
    objp = checker_object_points()
    obj, img = [], []
    size = None
    tries = 0
    keep_dir = getattr(op, "shots", None)              # a person at the overhead camera: every shot is checked and kept
    while len(obj) < n_views and tries < max_tries:
        op.place_checker(len(obj), n_views)
        tries += 1
        if keep_dir is not None:
            corners, text, rgb = checker_shot(camera, objp)
            size = rgb.shape[1::-1]
            keep_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(keep_dir / f"{tries:02d}{'' if corners is not None else '_refused'}.png"), rgb[..., ::-1])
            print(f"    {'OK:' if corners is not None else 'AGAIN:'} {text}")
            if corners is not None:
                obj.append(objp)
                img.append(corners)
            continue
        rgb = grab(camera, 2)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, CHECKER["inner"], flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
        obj.append(objp)
        img.append(corners)
    op.remove_boards()
    if len(obj) < 6:
        return dict(name="intrinsics", ok=False, error=f"only {len(obj)} usable checkerboard views", residuals={}, values={})
    fl = cv2.CALIB_FIX_K3
    K0 = None
    if size[0] != 640 or size[1] != 480:                # v4 webcams: square pixels, one radial term (a plain lens)
        K0 = np.array([[size[0], 0, size[0] / 2 - 0.5], [0, size[0], size[1] / 2 - 0.5], [0, 0, 1.0]])
        fl |= cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, size, K0, None, flags=fl)
    if K0 is not None and len(obj) > 8:                 # v4: leave out single bad views (mis-detected corners)
        e = np.array([np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, K, dist)[0].reshape(-1, 2) - c.reshape(-1, 2)) ** 2, -1)))
                      for o, c, r, t in zip(obj, img, rv, tv)])
        keep = np.flatnonzero(e < max(0.5, 2 * np.median(e)))
        if keep_dir is not None:
            print("    error per picture (px): " + ", ".join(f"{v:.2f}" for v in e))
        if 6 <= len(keep) < len(obj):
            obj, img = [obj[k] for k in keep], [img[k] for k in keep]
            rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, K0, None, flags=fl)
    res = dict(name="intrinsics", ok=bool(rms < 0.8), w=size[0], h=size[1], K=K.tolist(), dist=dist.ravel().tolist(),
               residuals=dict(rms_px=float(rms), views=len(obj)),
               values=dict(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2])))
    return res


def cal_table(camera, intr: dict, op, board_half_t: float = 0.0, board_y: float = 0.0) -> dict:
    """Camera pose in the table frame from the ArUco board (face = table + thickness). ``board_y``: where the board's
    centre lies on the table's y axis."""
    op.place_table_board()
    rgb = grab(camera, 3)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    prm.cornerRefinementWinSize = 3
    det = cv2.aruco.ArucoDetector(aruco_dictionary(), prm)
    corners, ids, _ = det.detectMarkers(gray)
    op.remove_boards()
    if ids is None or len(ids) < 4:
        return dict(name="table", ok=False, error=f"{0 if ids is None else len(ids)} markers detected (need >= 4)",
                    residuals={}, values={})
    board = aruco_board()
    objp, imgp = board.matchImagePoints(corners, ids)
    objp = objp.reshape(-1, 3).astype(np.float64)
    off = aruco_board_offset()
    # cv2 board coords (x right, y down, z into board) -> board frame (centre origin, y up, z out of the face)
    ob = np.c_[objp[:, 0] - off[0], -(objp[:, 1] - off[1]), np.zeros(len(objp))]
    ob[:, 1] += board_y
    ob[:, 2] += 2 * board_half_t           # the printed face is above the table plane by the board thickness
    K = np.asarray(intr["K"], float)
    dist = np.asarray(intr.get("dist", np.zeros(5)), float)
    ok, rvec, tvec = cv2.solvePnP(ob, imgp.reshape(-1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)
    rvec, tvec = cv2.solvePnPRefineLM(ob, imgp.reshape(-1, 2), K, dist, rvec, tvec)
    R_ct, _ = cv2.Rodrigues(rvec)                 # table -> OpenCV camera
    R_tc_cv = R_ct.T
    pos = (-R_tc_cv @ tvec).ravel()
    R_tc_mj = R_tc_cv @ CV_TO_MJ
    proj, _ = cv2.projectPoints(ob, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - imgp.reshape(-1, 2), axis=1)
    return dict(name="table", ok=bool(ok and err.mean() < 1.5), R=R_tc_mj.tolist(), pos=pos.tolist(),
                plane=dict(normal=[0, 0, 1], d=0.0), n_markers=int(len(ids)),
                residuals=dict(reproj_px_mean=float(err.mean()), reproj_px_max=float(err.max()), markers=int(len(ids))),
                values=dict(cam_height_m=float(pos[2])))


def safe_poses_for_base(ik) -> list[np.ndarray]:
    from visor.perception.wiggle_calib import wiggle_poses
    return wiggle_poses(ik)


def safe_poses_for_joints(ik) -> list[np.ndarray]:
    """~12 poses: each of the first 4 joints moved -/0/+ around two references (marker kept in view)."""
    from visor.perception.wiggle_calib import wiggle_poses
    poses = wiggle_poses(ik)
    ref = poses[0].copy()
    ref[0] -= 0.35
    for j, d in ((1, 0.18), (2, 0.2), (3, 0.35)):
        for s in (-1, 1):
            q = ref.copy()
            q[j] += s * d
            poses.append(np.r_[np.clip(q[:5], ik.lo, ik.hi), q[5]])
    return poses


def move_to(backend, q_goal: np.ndarray, max_steps: int = 120, tol: float = 0.01, settle: int = 6) -> bool:
    """Drive to a pose through the backend (and so through the safety layer), then settle."""
    q_goal = np.asarray(q_goal, float)
    for _ in range(max_steps):
        q = backend.joints()
        d = q_goal - backend.ctrl
        step = np.clip(d, -0.05, 0.05)       # <= 1 rad/s at 20 Hz; the safety layer clamps further
        backend.step(backend.ctrl + step)
        if np.max(np.abs(backend.joints()[:5] - q_goal[:5])) < tol and np.max(np.abs(d)) < 1e-6:
            break
    for _ in range(settle):
        backend.step(backend.ctrl)
    return bool(np.max(np.abs(backend.joints()[:5] - q_goal[:5])) < 3 * tol)


def collect_marker_views(backend, camera, poses) -> tuple[list, list]:
    Q, UV = [], []
    for q in poses:
        move_to(backend, q)
        uv = magenta_pixel(grab(camera, 2))
        if uv is not None:
            Q.append(backend.joints()[:5].copy())
            UV.append(uv)
    return Q, UV


def fit_reprojection(ik, cam: dict, Q, UV, base0=(0.0, 0.22, 0.0), fit_offsets: bool = False) -> dict:
    """Least squares: base (x, y, yaw) [+ encoder offsets of joints 0-3] so that FK markers project onto pixels."""
    Q = np.asarray(Q, float)
    UV = np.asarray(UV, float)
    n_off = 4 if fit_offsets else 0

    def resid(p):
        base = p[:3]
        off = np.r_[p[3:3 + n_off], np.zeros(5 - n_off)]
        out = []
        for q, uv in zip(Q, UV):
            mb = ik.fk_point(q + off, SPEC.marker_body, np.array(SPEC.marker_local))
            out.append(project(cam, base_to_world(base, mb))[0] - uv)
        r = np.concatenate(out)
        if n_off:
            r = np.r_[r, 2.0 * p[3:]]          # weak prior: offsets are small (radians, ~ px-scale weight)
        return r

    p0 = np.r_[base0, np.zeros(n_off)]
    sol = least_squares(resid, p0, method="lm" if len(UV) * 2 >= len(p0) + 2 else "trf", x_scale="jac")
    r = resid(sol.x)[: 2 * len(UV)].reshape(-1, 2)
    px = np.linalg.norm(r, axis=1)
    # pixel error -> mm at the marker's depth
    mm = []
    for q, e in zip(Q, px):
        mb = ik.fk_point(q, SPEC.marker_body, np.array(SPEC.marker_local))
        depth = float(-((base_to_world(sol.x[:3], mb)[0] - cam["pos"]) @ cam["R"])[2])
        mm.append(1000 * e * depth / cam["fx"])
    return dict(base=sol.x[:3].tolist(), offsets=sol.x[3:3 + n_off].tolist(), px=px.tolist(), mm=mm)


def cal_base(backend, camera, cam: dict, ik) -> dict:
    Q, UV = collect_marker_views(backend, camera, safe_poses_for_base(ik))
    if len(Q) < 4:
        return dict(name="base", ok=False, error=f"marker seen in {len(Q)} poses (need >= 4)", residuals={}, values={})
    f = fit_reprojection(ik, cam, Q, UV)
    rms_mm = float(np.sqrt(np.mean(np.square(f["mm"]))))
    return dict(name="base", ok=bool(rms_mm < 4.0), base=f["base"],
                residuals=dict(rms_mm=rms_mm, max_mm=float(np.max(f["mm"])), poses=len(Q)),
                values=dict(x=f["base"][0], y=f["base"][1], yaw_deg=math.degrees(f["base"][2])))


def cal_joints(backend, camera, cam: dict, ik, base) -> dict:
    """FK-vs-camera CHECK at ~12 poses (each of joints 1-4 moved -/+) with the calibrated base pose held fixed.
    Autonomy gate: RMS < 5 mm (also every pose < 10 mm).

    Encoder offsets are NOT fitted and applied: a shoulder-pan offset is exactly a base-yaw change and shoulder/elbow
    offsets trade off against base x/y, so they are not identifiable from marker views (tried on Mock: fitted offsets
    were off by ~2 deg while the residual still dropped). A joint-only fit is reported as a diagnostic."""
    Q, UV = collect_marker_views(backend, camera, safe_poses_for_joints(ik))
    if len(Q) < 8:
        return dict(name="joints", ok=False, error=f"marker seen in {len(Q)} poses (need >= 8)", residuals={}, values={})
    err = []
    for q, uv in zip(Q, UV):
        mb = ik.fk_point(q, SPEC.marker_body, np.array(SPEC.marker_local))
        pw = base_to_world(base, mb)
        depth = float(-((pw[0] - cam["pos"]) @ cam["R"])[2])
        err.append(1000 * float(np.linalg.norm(project(cam, pw)[0] - uv)) * depth / cam["fx"])
    rms = float(np.sqrt(np.mean(np.square(err))))
    diag = fit_reprojection(ik, cam, Q, UV, base0=base, fit_offsets=True)
    return dict(name="joints", ok=bool(rms < 5.0 and max(err) < 10.0), per_pose_mm=[round(e, 2) for e in err],
                diagnostic_offsets_deg=[round(math.degrees(o), 3) for o in diag["offsets"]],
                residuals=dict(rms_mm=rms, max_mm=float(max(err)), poses=len(Q)),
                values=dict(gate_mm=5.0))


def cal_colors(camera, op) -> dict:
    """Chroma statistics of each cube / bin colour under the current lighting (lighting-normalised rg-chromaticity +
    HSV hue), over the saturated pixels per colour family; re-runnable in ~30 s. On the real table only pixels that
    changed since a picture of the empty table count: shadows, white paper and wood have "colours" of their own."""
    empty = grab(camera, 3).astype(np.float32) if op.show_empty() else None
    op.show_color("all 3 cubes and all 3 bins")
    rgb = grab(camera, 3).astype(np.float32)
    s = rgb.sum(-1, keepdims=True) + 1e-6
    chrom = rgb / s
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] > 90
    if empty is not None:
        sat &= (np.abs(rgb - empty).max(-1) > 40) & (hsv[..., 2] > 35)
        sat = cv2.morphologyEx(sat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    least = 30 if empty is None else 300                   # a real cube covers about 1000 pixels
    fams = dict(red=((hsv[..., 0] < 8) | (hsv[..., 0] > 172)), green=(hsv[..., 0] > 45) & (hsv[..., 0] < 85),
                blue=(hsv[..., 0] > 100) & (hsv[..., 0] < 130), magenta=(hsv[..., 0] > 140) & (hsv[..., 0] < 170))
    out, ok = {}, True
    for name, m in fams.items():
        m = m & sat
        n = int(m.sum())
        if n < least:
            ok = ok and name == "magenta"      # the marker may be hidden; cubes/bins must be seen
            out[name] = dict(n=n)
            continue
        c, h = chrom[m], hsv[..., 0][m]
        if name == "red":                                  # red lies on both ends of the hue scale (0 and 179)
            h = (h + 90) % 180 - 90
        out[name] = dict(n=n, chroma_mean=c.mean(0).round(4).tolist(), chroma_std=c.std(0).round(4).tolist(),
                         hue_mean=float(np.round(h.mean() % 180, 2)), hue_std=float(np.round(h.std(), 2)),
                         sat_p10=float(np.percentile(hsv[..., 1][m], 10)), val_p10=float(np.percentile(hsv[..., 2][m], 10)))
    return dict(name="colors", ok=ok, colors=out, residuals={k: v["n"] for k, v in out.items()},
                values={k: v.get("hue_mean", -1) for k, v in out.items()})


def see_objects(camera, cam: dict, base, joints=None) -> tuple[dict, np.ndarray]:
    """What the detector used by the arm finds in the picture now: ({name: (x, y) or None}, marked RGB picture)."""
    from visor.control.ik import IKSolver
    from visor.perception.rgb_estimator import RGBEstimator
    est = RGBEstimator(cam, tuple(base), ik=IKSolver())
    if joints is not None:
        est.update_arm(joints)
    rgb = grab(camera, 1)
    b = est.detect_bins(rgb)
    bins = est.bin_xy_new
    est.bins_world = b if b is not None else np.where(np.isfinite(bins), bins, 3.0)     # an unseen bin: out of the way
    cubes, _, vis = est.detect_cubes(rgb)
    img, found = rgb.copy(), {}
    for kind, xy, ok, z in (("bin", bins, np.isfinite(bins).all(1), 0.03), ("cube", cubes[:, :2], vis, 0.025)):
        for i, name in enumerate(("red", "green", "blue")):
            found[f"{name} {kind}"] = tuple(np.round(xy[i], 4).tolist()) if ok[i] else None
            if ok[i]:
                u = tuple(int(v) for v in np.round(est.project(np.r_[xy[i], z][None])[0]))
                cv2.drawMarker(img, u, (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
                cv2.putText(img, f"{name} {kind}", (u[0] + 12, u[1] - 8), 0, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return found, img


# ---------------------------------------------------------------------- files
def write_result(res: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = res["name"]
    res = dict(res, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if name == "intrinsics":
        p = out_dir / "camera.yaml"
        p.write_text(yaml.safe_dump({k: res[k] for k in ("w", "h", "K", "dist", "residuals", "time")}), encoding="utf-8")
    elif name == "table":
        p = out_dir / "table.yaml"
        p.write_text(yaml.safe_dump({k: res[k] for k in ("R", "pos", "plane", "residuals", "time")}), encoding="utf-8")
    elif name == "colors":
        p = out_dir / "colors.yaml"
        p.write_text(yaml.safe_dump({k: res[k] for k in ("colors", "time")}), encoding="utf-8")
    else:
        p = out_dir / ("base_pose.json" if name == "base" else f"{name}.json")
        p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return p


def load_camera(out_dir: Path) -> dict | None:
    """Calibrated camera (intrinsics + table extrinsics) in the estimator's format, or None."""
    ci, ct = out_dir / "camera.yaml", out_dir / "table.yaml"
    if not (ci.exists() and ct.exists()):
        return None
    a = yaml.safe_load(ci.read_text(encoding="utf-8"))
    b = yaml.safe_load(ct.read_text(encoding="utf-8"))
    cam = cam_dict(np.asarray(a["K"]), a["w"], a["h"], np.asarray(b["R"]), np.asarray(b["pos"]), a.get("dist"))
    cs = out_dir / "surface.yaml"
    if cs.exists():                                        # the real table: see RGBEstimator.surface
        cam["surface"] = yaml.safe_load(cs.read_text(encoding="utf-8"))
    return cam


def calibrate_camera_mock(world, camera, seed: int = 0) -> dict | None:
    """Intrinsics + table calibration of a Mock world's (hidden, gap-shifted) camera, as the operator would do on the
    real rig before running episodes. Returns estimator camera parameters, or None if calibration failed."""
    d = world.scene.d
    d.qpos[:6] = SPEC.park_q              # a new world starts with the arm stretched out in front of the boards
    d.qvel[:6] = 0
    mujoco.mj_forward(world.scene.m, d)
    op = MockOperator(world, seed)
    intr = cal_intrinsics(camera, op, n_views=12)
    if not intr.get("ok"):
        return None
    tab = cal_table(camera, intr, op, board_half_t=SIM_BOARD_HALF_T, board_y=0.04 if world.scene.webcam else 0.0)
    if not tab.get("ok"):
        return None
    return cam_dict(np.asarray(intr["K"]), intr["w"], intr["h"], np.asarray(tab["R"]), np.asarray(tab["pos"]), intr["dist"])


# ---------------------------------------------------------------------- wrist camera (v4, overhead_wrist)
def cal_wrist_intrinsics(camera, op, n_views: int = 12) -> dict:
    """Checkerboard held 12-25 cm in front of the wrist camera."""
    place, op.place_checker = op.place_checker, op.place_checker_wrist
    try:
        r = cal_intrinsics(camera, op, n_views=n_views, max_tries=120)
    finally:
        op.place_checker = place
    return dict(r, name="wrist_intrinsics")


def cal_wrist_mount(camera, intr: dict, nominal: dict, op, jaw_q, n: int = 3) -> dict:
    """Orientation of the camera on its mount: the operator lets the gripper hold a cube; its place between the fingers
    is known, so its outline tells how the camera is tilted against the CAD mount. Independent of the arm's encoders."""
    from visor.perception.geomfit import _residuals
    from visor.perception.wrist_estimator import HELD_LOCAL, SITE_TO_JAW, WristEstimator
    from visor.perception.state_estimator import CUBE_HALF
    K = np.asarray(intr["K"], float)
    cam = dict(nominal, fx=float(K[0, 0]), fy=float(K[0, 0]), cx=float(K[0, 2]), cy=float(K[1, 2]), dist=np.asarray(intr["dist"], float).ravel())
    pts_all, per = [], []
    rv = np.zeros(3)
    R0, p0 = SITE_TO_JAW.T @ np.asarray(nominal["R"], float), SITE_TO_JAW.T @ np.asarray(nominal["pos"], float)
    pics = []
    for k in range(n):
        op.hold_cube(k)
        pics.append((grab(camera, 2), float(jaw_q())))
    op.release_cube()

    def fit(pts, x0):
        poly, buf = np.empty((16, 2)), np.empty((8, 2))

        def res(p):
            R = np.ascontiguousarray(R0 @ cv2.Rodrigues(p[:3].astype(float))[0])
            out = []
            for P in pts:
                r = np.empty(len(P))
                _residuals(np.array([0.0, 0.0, 0.0, p[3]]), P, HELD_LOCAL[2] - CUBE_HALF, CUBE_HALF, 2 * CUBE_HALF, R, p0, cam["fx"], r, poly, buf)
                out.append(r.copy())
            return np.r_[np.concatenate(out), 30 * p[:3], 3 * (p[3] - 0.3)]
        return least_squares(res, x0, loss="soft_l1", f_scale=1.0, diff_step=1e-4)
    x = np.r_[rv, 0.3]
    for it in range(3):
        est = WristEstimator(dict(cam, R=np.asarray(nominal["R"]) @ cv2.Rodrigues(x[:3])[0]), None)
        pts_all = []
        for rgb, jaw in pics:
            est.gm = est.mask.mask(jaw) if it else cv2.dilate(est.mask.mask(jaw), np.ones((7, 7), np.uint8))
            lab = est.labels(rgb)
            c = est.held_pixel()
            best = None
            for i in range(3):
                for b in est._blobs_px(((lab >> i) & 1).astype(np.uint8), 150)[:2]:
                    d = np.hypot(b[0] + b[2] / 2 - c[0], b[1] + b[3] / 2 - c[1])
                    if d < 25 and (best is None or d < best[0]):
                        best = (d, b)
            if best is None:
                continue
            uv = est._outline(best[1])
            uv = uv[est._valid(uv)]
            if len(uv) > 15:
                pts_all.append(np.ascontiguousarray(est.ideal(uv)))
        if not pts_all:
            return dict(name="wrist_mount", ok=False, error="no cube seen between the fingers", residuals={}, values={})
        s = fit(pts_all, x)
        x = s.x
    rms = float(np.sqrt(np.mean(np.square(s.fun[:-4]))))
    R = np.asarray(nominal["R"]) @ cv2.Rodrigues(x[:3])[0]
    return dict(name="wrist_mount", ok=bool(rms < 1.5 and np.linalg.norm(x[:3]) < 0.12), R=R.tolist(), pos=np.asarray(nominal["pos"]).tolist(),
                residuals=dict(rms_px=rms, pictures=len(pts_all)), values=dict(tilt_deg=float(np.degrees(np.linalg.norm(x[:3])))),
                fx=cam["fx"], cx=cam["cx"], cy=cam["cy"], w=cam["w"], h=cam["h"], dist=np.asarray(cam["dist"]).tolist())


def cal_wrist_focus(camera, op=None) -> dict:
    """Sharpness of the picture at working distance (8-15 cm); the M12 lens is turned by hand until it is highest."""
    g = cv2.cvtColor(grab(camera, 1), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    g = g[h // 4:3 * h // 4, w // 4:3 * w // 4]
    v = float(cv2.Laplacian(g, cv2.CV_32F).var() / max(1.0, g.mean()))
    return dict(name="wrist_focus", ok=v > 0.5, residuals=dict(sharpness=v),
                values=dict(advice="good" if v > 0.5 else "turn the lens ring a little in either direction and measure again"))


def wrist_cam_dict(r: dict) -> dict:
    return dict(fx=r["fx"], fy=r["fx"], cx=r["cx"], cy=r["cy"], w=r["w"], h=r["h"], px_offset=0.0, pos=np.asarray(r["pos"], float),
                R=np.asarray(r["R"], float), dist=np.asarray(r["dist"], float))


def load_wrist_camera(out_dir: str | Path) -> dict | None:
    p = Path(out_dir) / "wrist_mount.json"
    return wrist_cam_dict(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


def calibrate_wrist_mock(world, camera, seed: int = 0) -> dict | None:
    """Intrinsics + mount check of the Mock rig's wrist camera, as the operator does it on the real arm."""
    op = MockOperator(world, seed + 1)
    nominal = world.scene.wrist_mount()
    op.wrist_pose()
    intr = cal_wrist_intrinsics(camera, op)
    if not intr.get("ok"):
        return None
    r = cal_wrist_mount(camera, intr, nominal, op, lambda: world.scene.d.qpos[5])
    return wrist_cam_dict(r) if r["ok"] else None


# ---------------------------------------------------------------------- Mock rig (used by the app + tests)
@dataclass
class MockRig:
    world: object
    backend: object
    camera: object
    op: MockOperator
    wrist: object = None


def make_mock_rig(gaps=None, seed: int = 0) -> MockRig:
    from visor.hw.factory import make_mock_backend
    from visor.hw.mock_world import Gaps
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    gaps = gaps or Gaps.random(np.random.default_rng(seed), level=1.0)
    be = make_mock_backend(gaps, seed=seed, with_depth=False, wrist=True, wrist_cam=None)
    scfg = sample_scene(seed, "standard", make_reach_check(be.world.scene))
    be.reset_episode(scfg, SPEC.park_q)
    return MockRig(be.world, be, be.camera, MockOperator(be.world, seed), be.wrist)


def cal_wrist(camera, op, jaw_q, nominal: dict, n_views: int = 12) -> dict:
    """Everything the wrist camera needs once it is mounted: sharpness, lens, tilt on the mount."""
    if hasattr(op, "wrist_pose"):
        op.wrist_pose()
    focus = cal_wrist_focus(camera, op)
    intr = cal_wrist_intrinsics(camera, op, n_views)
    if not intr.get("ok"):
        return dict(name="wrist_mount", ok=False, error="wrist intrinsics: " + str(intr.get("error", "reprojection error too large")),
                    residuals=dict(intr.get("residuals", {}), **focus["residuals"]), values={}, intrinsics=intr)
    r = cal_wrist_mount(camera, intr, nominal, op, jaw_q)
    r["residuals"] = dict(r.get("residuals", {}), **focus["residuals"], intrinsics_rms_px=intr["residuals"].get("rms_px"))
    return dict(r, intrinsics=intr)


def score_against_truth(res: dict, rig: MockRig) -> dict:
    """Compare a Mock calibration with the hidden truth (scoring only)."""
    tr = rig.op.hidden_camera()
    s = {}
    if res["name"] == "intrinsics" and res.get("ok"):
        s["fx_err_pct"] = 100 * abs(res["values"]["fx"] - tr["fx"]) / tr["fx"]
        s["cx_err_px"] = abs(res["values"]["cx"] - tr["cx"])
    if res["name"] == "table" and res.get("ok"):
        s["cam_pos_err_mm"] = 1000 * float(np.linalg.norm(np.asarray(res["pos"]) - tr["pos"]))
        dR = np.asarray(res["R"]).T @ tr["R"]
        s["cam_rot_err_deg"] = math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        # operational accuracy: a point seen by the TRUE camera, located on the table plane (z = 0 and cube-top
        # height 25 mm) through the CALIBRATED camera — error in mm over the workspace
        intr = yaml.safe_load((Path(res.get("_out", "calib/mock")) / "camera.yaml").read_text(encoding="utf-8")) \
            if res.get("_out") else None
        if intr is not None:
            cal = cam_dict(np.asarray(intr["K"]), intr["w"], intr["h"], np.asarray(res["R"]), np.asarray(res["pos"]))
            errs = []
            for z in (0.0, 0.025):
                for x in np.linspace(-0.2, 0.2, 9):
                    for y in np.linspace(-0.12, 0.2, 9):
                        uv = project(tr, np.array([[x, y, z]]))[0]
                        errs.append(1000 * np.linalg.norm(ray_plane(cal, uv, z)[:2] - [x, y]))
            s["table_point_err_mm_mean"] = float(np.mean(errs))
            s["table_point_err_mm_max"] = float(np.max(errs))
    if res["name"] == "base" and res.get("base"):
        tb = rig.world.scene.cfg.base
        s["base_err_mm"] = 1000 * math.hypot(res["base"][0] - tb[0], res["base"][1] - tb[1])
        s["base_yaw_err_deg"] = abs(math.degrees(res["base"][2] - tb[2]))
        # a shoulder-pan encoder offset is indistinguishable from base yaw (reading = true + offset)
        s["base_yaw_err_deg_pan_offset_adjusted"] = abs(math.degrees(res["base"][2] - (tb[2] + rig.world.gaps.joint_offset_rad[0])))
    if res["name"] == "wrist_mount" and res.get("ok"):
        from visor.perception.wrist_estimator import HELD_LOCAL, SITE_TO_JAW
        sc = rig.world.scene
        c, g = sc.m.camera("wrist_cam").id, sc.site_grasp
        Rg = sc.d.site_xmat[g].reshape(3, 3)
        p, R = Rg.T @ (sc.d.cam_xpos[c] - sc.d.site_xpos[g]), Rg.T @ sc.d.cam_xmat[c].reshape(3, 3)
        hit = []                                       # points around the fingertips: true picture -> calibrated ray
        for x in (-0.03, 0.0, 0.03):
            for y in (-0.03, 0.0, 0.03):
                q = SITE_TO_JAW @ np.array([x, y, HELD_LOCAL[2]])
                d_true = R.T @ (q - p)
                d_cal = np.asarray(res["R"]).T @ (q - np.asarray(res["pos"]))
                f = sc.specs["wrist"].f * np.tan(np.radians(sc.specs["wrist"].fovy_render) / 2) / np.tan(np.radians(sc.m.cam_fovy[c]) / 2)
                uv = f * d_true[:2] / -d_true[2]
                hit.append(1000 * -d_cal[2] * np.linalg.norm(uv / res["fx"] - d_cal[:2] / -d_cal[2]))
        s["fingertip_err_mm_mean"], s["fingertip_err_mm_max"] = float(np.mean(hit)), float(np.max(hit))
    if res["name"] == "joints":
        s["hidden_offsets_deg"] = [round(math.degrees(o), 3) for o in rig.world.gaps.joint_offset_rad[:5]]
    return s


def run_all_mock(seed: int = 0, gaps=None, out_dir: str | Path = "calib/mock", steps=None) -> dict:
    rig = make_mock_rig(gaps, seed)
    out = Path(out_dir)
    results = {}
    steps = steps or ["intrinsics", "table", "base", "joints", "colors", "wrist"]
    cam = None
    for name in steps:
        t0 = time.time()
        if name == "intrinsics":
            r = cal_intrinsics(rig.camera, rig.op)
        elif name == "table":
            intr = results.get("intrinsics") or yaml.safe_load((out / "camera.yaml").read_text(encoding="utf-8"))
            r = cal_table(rig.camera, intr, rig.op, board_half_t=SIM_BOARD_HALF_T,
                          board_y=0.04 if rig.world.scene.webcam else 0.0)
        elif name in ("base", "joints"):
            cam = cam or load_camera(out)
            if cam is None:
                r = dict(name=name, ok=False, error="run intrinsics + table first", residuals={}, values={})
            elif name == "base":
                r = cal_base(rig.backend, rig.camera, cam, rig.backend.ik)
            else:
                b = results.get("base", {}).get("base") or json.loads((out / "base_pose.json").read_text())["base"]
                r = cal_joints(rig.backend, rig.camera, cam, rig.backend.ik, b)
        elif name == "colors":
            r = cal_colors(rig.camera, rig.op)
        elif name == "wrist":
            r = cal_wrist(rig.wrist, rig.op, lambda: rig.world.scene.d.qpos[5], rig.world.scene.wrist_mount())
        else:
            raise ValueError(name)
        r["seconds"] = round(time.time() - t0, 1)
        r["_out"] = str(out)
        if r.get("ok") and name == "intrinsics":
            write_result(r, out)
        r["truth_check"] = score_against_truth(r, rig)
        r.pop("_out", None)
        r["source"] = "mock"
        if r.get("ok"):
            write_result(r, out)
        results[name] = r
    return results


def run_mock_calibration(name: str, seed: int = 0) -> dict:
    """One sub-command on a fresh Mock rig (Mission Control's calibration panel)."""
    if name == "wiggle":
        name = "base"
    steps = {"intrinsics": ["intrinsics"], "table": ["intrinsics", "table"], "base": ["intrinsics", "table", "base"],
             "joints": ["intrinsics", "table", "base", "joints"], "colors": ["colors"], "wrist": ["wrist"]}[name]
    res = run_all_mock(seed=seed, steps=steps)
    r = res[name]
    r["residuals"] = dict(r.get("residuals", {}), **{k: v for k, v in r.get("truth_check", {}).items()
                                                     if not isinstance(v, list)})
    return {k: v for k, v in r.items() if k in ("name", "ok", "residuals", "values", "error", "seconds", "truth_check")}
