"""Damped-least-squares inverse kinematics for the gripper site (SO-101 in v2, SO-ARM100 in v1; see robot_spec).

The arm has 5 arm DoF (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll) + jaw.
We solve for a full top-down gripper pose: position of ``grasp_site`` plus an
orientation whose finger axis points straight down and whose jaw-closing axis
has a requested yaw. 5 DoF is exactly enough for this (the arm plane is set
by the base rotation, the wrist roll sets the yaw).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from visor.control import fast_ik
from visor.robot_spec import SPEC

ARM_JOINTS = list(SPEC.arm_joints)
N_ARM = 5
HOME_Q = SPEC.home_q.copy()


def kinematic_model(xml_path: str) -> mujoco.MjModel:
    """The scene without mesh geometry (IK needs kinematics only): ~10x less memory per process."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    for m in list(spec.meshes):
        spec.delete(m)
    return spec.compile()


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def target_rotation(yaw: float) -> np.ndarray:
    """Rotation matrix (base <- site) for a top-down gripper with jaw axis at ``yaw``.

    Site local x = jaw closing axis (horizontal, yaw), local y = up (fingers point -y = down).
    """
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, 1.0])
    z = _cross(x, y)
    return np.stack([x, y, z], axis=1)


class IKSolver:
    """DLS IK on a private MjData so it never disturbs the simulation state."""

    def __init__(self, xml_path: str | None = None, site: str = "grasp_site"):
        """Loads a private copy of the model with the base at the origin: IK works in the ROBOT BASE frame."""
        if xml_path is None:
            xml_path = str(SPEC.scene_xml)
        model = kinematic_model(xml_path)
        bid = model.body("Base").id
        model.body_pos[bid] = 0.0
        model.body_quat[bid] = [1, 0, 0, 0]
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.lo = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 0].copy()
        self.hi = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 1].copy()
        self._cache: dict = {}
        self._recent: list = []  # (pos, yaw, q5) of recent top-down solutions, for warm starts
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        # v3: compiled kinematics (visor.control.fast_ik); ``compiled = False`` runs the v2 MuJoCo/numpy solver
        c = fast_ik.chain_of(model, self.site, [model.joint(j).id for j in ARM_JOINTS])
        self._chain = tuple(np.ascontiguousarray(c[k], float) for k in ("Rf", "pf", "axis", "anchor", "Re", "pe"))
        self.compiled = True

    def reset_history(self) -> None:
        """Forget cached solutions and warm starts (they make results depend on call history)."""
        self._cache.clear()
        self._recent.clear()

    # ------------------------------------------------------------------
    def fk(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Site position and rotation (world frame) for arm joints ``q5``."""
        if self.compiled:
            p, R, J = np.empty(3), np.empty((3, 3)), np.empty((6, N_ARM))
            fast_ik.fk_jac(*self._chain, np.ascontiguousarray(q5, float)[:N_ARM], p, R, J)
            return p, R
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def fk_point(self, q5: np.ndarray, body: str, local: np.ndarray) -> np.ndarray:
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ local

    def natural_yaw(self, target_xy: np.ndarray) -> float:
        """Jaw yaw that keeps the wrist roll near its neutral value (perpendicular to the arm)."""
        v = np.asarray(target_xy)[:2]
        return math.atan2(v[1], v[0]) + math.pi / 2  # perpendicular to the radial direction (base frame)

    def best_yaw(self, target_xy: np.ndarray, cube_yaw: float) -> float:
        """Among the 4 symmetric grasp yaws of a cube, pick the one closest to the natural yaw."""
        nat = self.natural_yaw(target_xy)
        k = round(wrap(nat - cube_yaw) / (math.pi / 2))
        return wrap(cube_yaw + k * math.pi / 2)

    # open-gripper fingertip offsets along the site x axis (jaw-closing axis): moving jaw on +x, fixed finger on -x
    MOVING_TIP, FIXED_TIP = (0.040, -0.022) if SPEC.name == "so101" else (0.030, -0.020)

    def clear_yaw(self, target_xy: np.ndarray, cube_yaw: float, bins_xy=None, others_xy=None,
                  bin_half: float = 0.044, want: float = 0.02) -> float:
        """Grasp yaw among the cube's 4 symmetric yaws: the natural one unless an open fingertip would come within
        ``want`` of a bin wall or another cube (v2: the SO-101's long moving jaw landed on bin walls, and a jaw
        blocked by a wall was then read as a held cube). Wrist-roll feasibility is left to IK (roll range ~ +-160 deg).
        """
        if self.compiled:
            e = np.zeros((0, 2))
            b = e if bins_xy is None else np.ascontiguousarray(bins_xy, float).reshape(-1, 2)
            o = e if others_xy is None or len(others_xy) == 0 else np.ascontiguousarray(others_xy, float).reshape(-1, 2)
            return fast_ik.clear_yaw(float(target_xy[0]), float(target_xy[1]), float(cube_yaw), b, o, self.MOVING_TIP,
                                     self.FIXED_TIP, bin_half, want)
        nat = self.natural_yaw(target_xy)
        p = np.asarray(target_xy, float)[:2]
        best, best_cost = None, None
        for k in range(4):
            y = wrap(cube_yaw + k * math.pi / 2)
            u = np.array([math.cos(y), math.sin(y)])
            clear = want
            for tip in (p + self.MOVING_TIP * u, p + self.FIXED_TIP * u):
                if bins_xy is not None:
                    for b in np.asarray(bins_xy, float):
                        d_in = bin_half - np.max(np.abs(tip - b))          # >0: inside the bin square
                        # distance to the wall ring (4 mm thick): inside -> distance to inner face; outside -> to outer face
                        dw = abs(d_in) - (0.004 if d_in > 0 else 0.0)
                        if np.max(np.abs(p - b)) < bin_half:              # target inside this bin: walls only matter
                            dw = (bin_half - 0.004) - np.max(np.abs(tip - b))
                        clear = min(clear, dw)
                if others_xy is not None:
                    for o in np.asarray(others_xy, float):
                        clear = min(clear, float(np.linalg.norm(tip - o)) - 0.018)
            cost = -10.0 * min(clear, want) + 0.05 * abs(wrap(nat - y))
            if best_cost is None or cost < best_cost:
                best, best_cost = y, cost
        return best

    # finger footprints at grasp height, measured from the SO-101 collision meshes (site frame, jaw axis): fixed finger
    # [-32.1, -17.5] mm, moving finger [inner, outer] as a function of the jaw angle; both +-8 mm wide
    JAWS = np.array([0.45, 0.36, 0.30, 0.26])
    JAW_IN = np.array([0.0272, 0.0215, 0.0176, 0.0150])
    JAW_OUT = np.array([0.0438, 0.0368, 0.0330, 0.0306])
    FIXED_IN, FIXED_OUT, FINGER_HALF_W = 0.0175, 0.0321, 0.008

    def grasp_options(self, target_xy, cube_yaw: float, bins_xy=None, others_xy=None, bin_yaw: float = 0.0,
                      want: float = 0.006) -> np.ndarray:
        """Ranked grasps (rows: cost, yaw, jaw opening, shift along the jaw axis, clearance), best first."""
        e = np.zeros((0, 2))
        b = e if bins_xy is None else np.ascontiguousarray(bins_xy, float).reshape(-1, 2)
        o = e if others_xy is None or len(others_xy) == 0 else np.ascontiguousarray(others_xy, float).reshape(-1, 2)
        G = fast_ik.grasp_options(float(target_xy[0]), float(target_xy[1]), float(cube_yaw), float(bin_yaw), b, o,
                                  self.JAWS, self.JAW_IN, self.JAW_OUT, self.FIXED_IN, self.FIXED_OUT,
                                  self.FINGER_HALF_W, 0.0125, want)
        return G[np.argsort(G[:, 0], kind="stable")]

    def solve(
        self,
        pos: np.ndarray,
        yaw: float,
        q_init: np.ndarray | None = None,
        iters: int = 60,
        tol: float = 1.5e-3,
        rot_weight: float = 0.15,
        damping: float = 0.02,
    ) -> tuple[np.ndarray, float]:
        """Return (q5, position error in m). The orientation is weighted lower than position."""
        q = (HOME_Q[:N_ARM] if q_init is None else np.asarray(q_init, float)[:N_ARM]).copy()
        if self.compiled:
            q, err, self._last_tilt = fast_ik.solve(*self._chain, self.lo, self.hi, np.ascontiguousarray(pos, float),
                                                    float(yaw), np.ascontiguousarray(q), iters, tol, rot_weight, damping)
            return q, err
        Rt = target_rotation(yaw)
        err_p = 1.0
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            er = 0.5 * (_cross(R[:, 0], Rt[:, 0]) + _cross(R[:, 1], Rt[:, 1]) + _cross(R[:, 2], Rt[:, 2]))
            err_p = float(np.linalg.norm(ep))
            if err_p < tol and np.linalg.norm(er) < 0.03:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, self.dadr], rot_weight * self.jacr[:, self.dadr]])
            e = np.concatenate([ep, rot_weight * er])
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.5:
                dq *= 0.5 / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, _ = self.fk(q)
        return q, float(np.linalg.norm(pos - p))

    def tilt(self, q5: np.ndarray) -> float:
        """Angle (rad) between the finger axis and straight down."""
        _, R = self.fk(q5)
        return float(math.acos(np.clip(R[2, 1], -1, 1)))

    _SEEDS = [np.array(q, float) for q in SPEC.ik_seeds]
    table = None          # upgrade J: visor.control.ik_table.IKTable (set via IKSolver.enable_table())

    @classmethod
    def enable_table(cls, on: bool = True) -> None:
        if on and cls.table is None:
            from visor.control.ik_table import IKTable
            cls.table = IKTable.load()
        elif not on:
            cls.table = None

    def solve_robust(self, pos: np.ndarray, yaw: float, q_init: np.ndarray | None = None,
                     allow_tilt: bool = True, tol: float = 0.003) -> tuple[np.ndarray, float, bool]:
        """Top-down IK with multi-start; if infeasible and ``allow_tilt``, fall back to position priority.

        Returns (q5, position error, top_down_ok).
        """
        key = (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4), round(float(yaw), 3), allow_tilt)
        hit = self._cache.get(key)
        if hit is not None:
            return hit[0].copy(), hit[1], hit[2]
        res = None
        # warm start from the nearest recent solution (candidate variants differ by ~1 cm): usually 2-4 iterations.
        # Entries remember whether the neighbour was top-down feasible; near an infeasible neighbour we go straight
        # to the position-priority (tilted) solve instead of repeating the expensive multi-start.
        if self._recent:
            P = np.array([r[0] for r in self._recent])
            d = np.linalg.norm(P - np.asarray(pos, float)[None], axis=1)
            k = int(np.argmin(d))
            _, ryaw, rq, rok = self._recent[k]
            if d[k] < 0.03 and abs(wrap(ryaw - yaw)) < 0.4:
                q, e = self.solve(pos, yaw, rq, iters=25)
                if e < tol and self.tilt(q) < 0.12:
                    res = (q, e, True)
                elif not rok and allow_tilt and d[k] < 0.015:
                    # neighbour was not top-down feasible either: best-effort tilted solve from its solution
                    q2, e2 = self.solve(pos, yaw, rq, iters=40, rot_weight=0.02)
                    res = (q2, e2, False)
        if res is None and self.table is not None:
            q_t, feasible = self.table.lookup(self, np.asarray(pos, float), float(yaw))
            if q_t is not None:
                q, e = self.solve(pos, yaw, q_t, iters=30)
                if e < tol and self.tilt(q) < 0.12:
                    res = (q, e, True)
            if res is None and not feasible and allow_tilt:
                # outside the top-down reachable region: skip the multi-start, position-priority solve
                init = q_t if q_t is not None else (q_init if q_init is not None else self._SEEDS[0])
                init = np.asarray(init, float)[:5].copy()
                init[0] = SPEC.pan_sign * wrap(math.atan2(pos[1], pos[0]) + math.pi / 2)
                q2, e2 = self.solve(pos, yaw, init, iters=80, rot_weight=0.02)
                res = (q2, e2, False)
        if res is None:
            res = self._solve_robust(pos, yaw, q_init, allow_tilt, tol)
        if res[2] or allow_tilt:
            self._recent.append((np.asarray(pos, float).copy(), float(yaw), res[0].copy(), bool(res[2])))
            if len(self._recent) > 64:
                self._recent.pop(0)
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[key] = (res[0].copy(), res[1], res[2])
        return res

    def _solve_robust(self, pos, yaw, q_init, allow_tilt, tol):
        best = None
        inits = ([] if q_init is None else [np.asarray(q_init)[:5]]) + self._SEEDS
        for k, init in enumerate(inits):
            init = init.copy()
            if k > 0 or q_init is None:  # aim the base rotation at the target (base frame)
                init[0] = SPEC.pan_sign * wrap(math.atan2(pos[1], pos[0]) + math.pi / 2)
            q, e = self.solve(pos, yaw, init)
            ok = e < tol and self.tilt(q) < 0.12
            if ok:
                return q, e, True
            if k == 0 and allow_tilt and q_init is not None:
                # warm start: accept a slightly tilted gripper quickly (lifts / carries near the reach limit)
                q2, e2 = self.solve(pos, yaw, q, iters=40, rot_weight=0.02)
                if e2 < tol:
                    return q2, e2, False
            if best is None or e < best[1]:
                best = (q, e)
        if allow_tilt:
            q, e = self.solve(pos, yaw, best[0], iters=80, rot_weight=0.02)
            if e < best[1]:
                best = (q, e)
        return best[0], best[1], False
