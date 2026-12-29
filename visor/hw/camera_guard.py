"""Distance between the wrist camera and the rest of the arm, for the real gripper.

On this arm the camera sits on the other face of the gripper than in the model the planner was trained with
(config.yaml hw.wrist_camera_side: opposite). At the planner's wrist roll (about +94 deg) it hangs DOWN, on the arm's side
of the gripper, and comes within 2 mm of the arm when a cube closer than about 15 cm to the base axis is grasped. The
planner does not know that, so real scenes keep cubes farther out and RealSafety refuses targets that bring them too close.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from visor.robot_spec import SPEC

MIN_MM = 6.0
MIN_CUBE_REACH, MIN_BIN_REACH = 0.160, 0.135          # m from the base-turn axis (measured in the twin with the gripper upright)
MOUNT = "wrist_cam_mount_32x32_so101"
LINKS = ("Base", "base", "shoulder", "upper_arm", "lower_arm")


def reach_ok(cfg) -> bool:
    """Are all cubes and bins far enough from the base for a camera that hangs down?"""
    bx, by = cfg.base[:2]
    far = lambda P, r: all(math.hypot(x - bx, y - by) >= r for x, y in P)
    return far(cfg.cube_xy, MIN_CUBE_REACH) and far(cfg.bin_xy, MIN_BIN_REACH)


def camera_down(hw: dict, real: bool = True) -> bool:
    return real and hw.get("wrist_camera_side") == "opposite"


_reach = None


def sample_real(seed: int, condition: str):
    """Scene for the real arm with its camera down. Always checked in the twin, so that every script (and the printed
    layouts) gives the same scene for the same seed."""
    global _reach
    from visor.sim.randomize import sample_scene
    if _reach is None:
        from visor.sim.scene import Scene, make_reach_check
        _reach = make_reach_check(Scene())
    return sample_scene(seed, condition, lambda c: reach_ok(c) and _reach(c), max_tries=400, cube_r_min=MIN_CUBE_REACH)


def describe(cfg) -> str:
    """Where the operator puts everything, in millimetres of the table frame (centre of the ArUco board)."""
    rows = [f"  {c:5s} bin at x={1000 * x:+.0f}, y={1000 * y:+.0f} mm" for c, (x, y) in zip(("red", "green", "blue"), cfg.bin_xy)]
    rows += [f"  {c:5s} cube at x={1000 * x:+.0f}, y={1000 * y:+.0f} mm, turned {math.degrees(w):+.0f} deg"
             for c, (x, y), w in zip(("red", "green", "blue"), cfg.cube_xy, cfg.cube_yaw)]
    return "\n".join(rows)


class CameraClearance:
    def __init__(self):
        from visor.sim.scene import Scene
        s = Scene()
        s.set_camera_side(True)
        self.m, self.d = s.m, mujoco.MjData(s.m)
        m = self.m
        mesh = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        name = lambda g: m.mesh(m.geom_dataid[g]).name
        self.cam = next(g for g in mesh if name(g) == MOUNT)
        self.pts = self._points(self.cam, 500)
        seen, self.links = set(), []
        for g in mesh:
            key = (m.geom_bodyid[g], m.geom_dataid[g], tuple(m.geom_pos[g].round(5)))
            if m.body(m.geom_bodyid[g]).name in LINKS and key not in seen:       # visual and collision copies are the same
                seen.add(key)
                self.links.append((g, cKDTree(self._points(g, 6000))))
        s.close()

    def _points(self, g: int, n: int) -> np.ndarray:
        """Points spread evenly over the surface of mesh geom ``g`` (its own frame)."""
        m, k = self.m, self.m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        T = V[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]].astype(float)
        a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        rng = np.random.default_rng(0)
        i, w = rng.choice(len(T), n, p=a / a.sum()), rng.dirichlet([1, 1, 1], n)
        return np.einsum("nj,njc->nc", w, T[i])

    def mm(self, q, within: float = math.inf) -> float:
        """Smallest distance (mm); inf if there is nothing within ``within`` metres (a small limit is much faster)."""
        d = self.d
        d.qpos[:6] = np.asarray(q, float)[:6]
        mujoco.mj_kinematics(self.m, d)
        P = self.pts @ d.geom_xmat[self.cam].reshape(3, 3).T + d.geom_xpos[self.cam]
        return 1000 * min(float(t.query((P - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3), distance_upper_bound=within)[0].min()) for g, t in self.links)

    def refuses(self, q_now, q_next) -> bool:
        """Too close AND getting closer: moving away is always allowed."""
        near = 1.5 * MIN_MM / 1000
        b = self.mm(q_next, near)
        return b < MIN_MM and b < self.mm(q_now, near) - 1e-6
