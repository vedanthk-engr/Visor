"""MuJoCo scene wrapper: build, randomize, reset, step, render, ground-truth state.

Ground-truth state is exposed for *data labelling and evaluation only*. The
planner observes the scene through :mod:`visor.perception.state_estimator`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np

from visor.control.ik import HOME_Q, IKSolver
from visor.profile import V4
from visor.robot_spec import SPEC
from visor.sim.randomize import COLORS, SceneConfig

ROOT = Path(__file__).resolve().parents[2]
SCENE_XML = SPEC.scene_xml

JAW_OPEN = SPEC.jaw_open
JAW_CLOSED = SPEC.jaw_closed
TABLE_Z = 0.0
CUBE_HALF = 0.0125
BIN_HALF_INNER = 0.040
# v2 sorted rule (v1 counted a cube resting ON a bin rim as sorted): the cube's top face must be below the rim
# (+5 mm tolerance) AND its centre at least 8 mm inside the inner footprint. Kept off for the frozen v1 system.
STRICT_SORTED = SPEC.name != "so100"
SORT_FOOTPRINT = 0.032       # |centre - bin centre| per axis (cube lying flat inside: <= 0.0275)
SORT_MAX_Z = 0.0225          # centre height: top face (centre + 12.5 mm) below the 30 mm rim + 5 mm


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Scene:
    """One simulated sorting workspace (arm model from :mod:`visor.robot_spec`)."""

    def __init__(self, timestep: float = 0.002, control_hz: int = 20, simplified_grasp: bool = False):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.m.opt.timestep = timestep
        self.d = mujoco.MjData(self.m)
        self.n_sub = int(round(1.0 / control_hz / timestep))
        self.dt = 1.0 / control_hz
        self.simplified_grasp = simplified_grasp
        m = self.m
        self.base_bid = m.body("Base").id
        self.cube_bids = [m.body(f"cube_{c}").id for c in COLORS]
        self.cube_gids = [m.geom(f"cube_{c}_g").id for c in COLORS]
        self.cube_qadr = [m.jnt_qposadr[m.joint(f"cube_{c}_jnt").id] for c in COLORS]
        self.cube_dadr = [m.jnt_dofadr[m.joint(f"cube_{c}_jnt").id] for c in COLORS]
        self.bin_bids = [m.body(f"bin_{c}").id for c in COLORS]
        self.weld_ids = [m.equality(f"grip_{c}").id for c in COLORS]
        self.table_gid = m.geom("table").id
        self.site_grasp = m.site("grasp_site").id
        self.fixed_jaw_bid = m.body(SPEC.fixed_jaw_body).id
        self.moving_jaw_bid = m.body(SPEC.moving_jaw_body).id
        arm_bodies = {m.body(n).id for n in SPEC.arm_bodies}
        self.arm_geom = np.array([m.geom_bodyid[g] in arm_bodies for g in range(m.ngeom)])
        self.jaw_geom = np.array([m.geom_bodyid[g] in (self.fixed_jaw_bid, self.moving_jaw_bid) for g in range(m.ngeom)])
        self.bin_geom = np.array([m.geom_bodyid[g] in self.bin_bids for g in range(m.ngeom)])
        self.key_light, self.fill_light = m.light("key").id, m.light("fill").id
        self._nominal = dict(light_dir=m.light_dir.copy(), light_diffuse=m.light_diffuse.copy(),
                             light_cast=m.light_castshadow.copy(), mat_rgba=m.mat_rgba.copy(),
                             table_mat=int(m.geom_matid[self.table_gid]))
        self.ik = IKSolver(str(SCENE_XML))  # base-frame IK
        self._renderers: dict = {}
        self.cfg: SceneConfig | None = None
        self.ctrl = HOME_Q.copy()
        self.events = {"collision": 0, "estop": 0}
        self.contact_forces: list[float] = []   # v5: peak contact force (N) of every contact step this episode
        self.contact_link: list[bool] = []      # v5: a non-finger link touched something in that step
        self.contact_kind: list[str] = []       # v5 Stage 3: "<arm part>-<object>" of the strongest contact in that step
        self.contact_load: list[float] = []     # v5: peak servo load / torque limit in that step
        self._noise_rng = np.random.default_rng(0)
        # v3 domain randomisation (visor.sim.domain_rand); neutral by default
        self.wrist_gain = None             # RGB gain of the wrist picture (None: normal light)
        self.q_offset = np.zeros(6)        # encoder zero error: measured = true + offset
        self.latency_sub = 0               # command latency in physics substeps (0-50 = 0-100 ms)
        self.rgb_gain = None               # per-channel colour gain of the overhead camera
        self.cam_override: dict | None = None
        self._hist = [HOME_Q.copy()] * 3   # last three actuator targets (true joint frame)
        self.webcam = V4 and SPEC.name == "so101"      # v4: webcam optics and sensor (visor.cameras); v3: ideal RGB-D
        self.want_depth = False            # v4 debug option (perception.depth): also render a depth picture
        if self.webcam:
            self._init_cameras()

    # ------------------------------------------------------------------ v4 cameras
    def _init_cameras(self) -> None:
        from visor.cameras import Lens, Look, Sensor, load_specs
        self.specs = load_specs()
        self.lens = {k: Lens(s) for k, s in self.specs.items()}
        self.sensor = {k: Sensor(s.w, s.h, Look()) for k, s in self.specs.items()}
        self.look_level = 1.0              # how much webcams differ from episode to episode (0 = always the same)
        self.looks: dict | None = None     # fixed appearance instead of a random one (Mock rig, perception tests)
        self.motion_blur = True
        for s in self.specs.values():
            c = self.m.camera(s.mj_name).id
            self.m.cam_fovy[c] = s.fovy_render
            if s.pos is not None:
                self.m.cam_pos[c] = s.pos
        self.wrist_mount()                 # measured on the nominal model, before any Mock gap is applied

    def _new_looks(self, seed: int) -> None:
        from visor.cameras import Look
        for i, (k, s) in enumerate(self.sensor.items()):
            r = np.random.default_rng([seed, 77 + i])
            s.rng = np.random.default_rng([seed, 99 + i])
            s.set_look(self.looks[k] if self.looks else Look.random(r, self.look_level, wrist=k == "wrist"))

    def _photo(self, key: str) -> np.ndarray:
        """One picture as the camera delivers it: lens distortion, exposure, colour cast, blur, noise, JPEG."""
        s, d = self.specs[key], self.d
        img = self.render(s.mj_name, s.w, s.h)
        if self.motion_blur and np.abs(d.qvel[:6]).max() > 0.15:        # ~20 ms exposure: average of two arm poses
            q = d.qpos.copy()
            d.qpos[:6] -= 0.02 * d.qvel[:6]
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_camlight(self.m, d)
            img = cv2.addWeighted(img, 0.5, self.render(s.mj_name, s.w, s.h), 0.5, 0)
            d.qpos[:] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_camlight(self.m, d)
        if key == "overhead" and self.rgb_gain is not None:
            img = np.clip(img * self.rgb_gain, 0, 255).astype(np.uint8)
        if key == "wrist" and self.wrist_gain is not None:           # v5 suite "dark_wrist"
            img = np.clip(img * self.wrist_gain, 0, 255).astype(np.uint8)
        return self.sensor[key](self.lens[key](img), float(d.time))

    def observe_wrist(self) -> np.ndarray:
        """Picture of the wrist camera (v4)."""
        return self._photo("wrist")

    def wrist_mount(self) -> dict:
        """Nominal wrist camera relative to the grasp point: ``p``/``R`` (gripper frame <- camera) and the intrinsics."""
        if getattr(self, "_mount", None) is None:
            d = mujoco.MjData(self.m)
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_camlight(self.m, d)
            c, s = self.m.camera("wrist_cam").id, self.site_grasp
            Rg = d.site_xmat[s].reshape(3, 3)
            sp = self.specs["wrist"]
            self._mount = dict(sp.params(Rg.T @ (d.cam_xpos[c] - d.site_xpos[s]), Rg.T @ d.cam_xmat[c].reshape(3, 3)))
        return dict(self._mount)

    camera_opposite = False

    def set_camera_side(self, opposite: bool) -> None:
        """Real arm only: put the wrist camera on the other face of the gripper (mirror of the one-piece mount at the
        plane through the wrist-roll axis; the rest of that part is symmetric to 0.3 mm). Same call undoes it."""
        if opposite == self.camera_opposite:
            return
        self.camera_opposite, self._mount, m = opposite, None, self.m
        S, R, out = np.diag([1.0, -1.0, 1.0]), np.zeros(9), np.zeros(4)
        k = m.mesh("wrist_cam_mount_32x32_so101").id
        span = lambda a, n: slice(int(a), int(a) + int(n))
        v, n, f = span(m.mesh_vertadr[k], m.mesh_vertnum[k]), span(m.mesh_normaladr[k], m.mesh_normalnum[k]), span(m.mesh_faceadr[k], m.mesh_facenum[k])
        G = np.flatnonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == k))
        mujoco.mju_quat2Mat(R, m.geom_quat[G[0]])
        A, p = R.reshape(3, 3), m.geom_pos[G[0]]
        M, t = A.T @ S @ A, A.T @ (S @ p - p)
        m.mesh_vert[v] = m.mesh_vert[v] @ M.T + t
        m.mesh_normal[n] = m.mesh_normal[n] @ M.T
        m.mesh_face[f], m.mesh_facenormal[f] = m.mesh_face[f][:, ::-1].copy(), m.mesh_facenormal[f][:, ::-1].copy()
        y = span(m.mesh_polyadr[k], m.mesh_polynum[k])
        m.mesh_polynormal[y] = m.mesh_polynormal[y] @ M.T
        for a, c in zip(m.mesh_polyvertadr[y], m.mesh_polyvertnum[y]):
            m.mesh_polyvert[span(a, c)] = m.mesh_polyvert[span(a, c)][::-1].copy()
        lo, hi = m.mesh_vert[v].min(0), m.mesh_vert[v].max(0)
        m.geom_aabb[G] = np.r_[(lo + hi) / 2, (hi - lo) / 2]
        m.geom_rbound[G] = np.linalg.norm(m.mesh_vert[v], axis=1).max()
        b = m.body("wrist_camera_mount").id
        m.body_pos[b] = S @ m.body_pos[b]
        mujoco.mju_quat2Mat(R, m.body_quat[b])
        mujoco.mju_mat2Quat(out, (S @ R.reshape(3, 3) @ np.diag([-1.0, 1.0, 1.0])).ravel())
        m.body_quat[b] = out
        for r in self._renderers.values():
            self.upload_mount(r)

    def upload_mount(self, r) -> None:
        """Tell an open renderer that the mount's mesh has changed."""
        if r._gl_context:
            r._gl_context.make_current()
        mujoco.mjr_uploadMesh(self.m, r._mjr_context, self.m.mesh("wrist_cam_mount_32x32_so101").id)

    def wrist_params(self) -> dict:
        """True intrinsics of the wrist camera; its pose comes from forward kinematics (``wrist_mount``)."""
        c = self.m.camera("wrist_cam").id
        return self.specs["wrist"].params(self.d.cam_xpos[c], self.d.cam_xmat[c].reshape(3, 3))

    # ------------------------------------------------------------------ setup
    def apply_config(self, cfg: SceneConfig) -> None:
        """Write a :class:`SceneConfig` into the model (base pose, bins, lights, table)."""
        m = self.m
        self.cfg = cfg
        bx, by, byaw = cfg.base
        m.body_pos[self.base_bid] = [bx, by, 0.0]
        m.body_quat[self.base_bid] = yaw_quat(byaw)
        for j, (x, y) in enumerate(cfg.bin_xy):
            m.body_pos[self.bin_bids[j]] = [x, y, 0.0]
        m.light_dir[:] = self._nominal["light_dir"]
        m.light_diffuse[:] = self._nominal["light_diffuse"]
        m.light_castshadow[:] = self._nominal["light_cast"]
        d = np.asarray(cfg.light_dir, float)
        m.light_dir[self.key_light] = d / np.linalg.norm(d)
        m.light_diffuse[self.key_light] = self._nominal["light_diffuse"][self.key_light] * cfg.light_scale * np.asarray(cfg.light_tint)
        m.light_diffuse[self.fill_light] = self._nominal["light_diffuse"][self.fill_light] * cfg.light_scale * np.asarray(cfg.light_tint)
        m.light_castshadow[self.key_light] = bool(cfg.shadows)
        m.mat_rgba[:] = self._nominal["mat_rgba"]
        mid = m.material(cfg.table_material).id
        m.geom_matid[self.table_gid] = mid
        if cfg.table_rgba is not None:
            m.mat_rgba[mid] = cfg.table_rgba

    def reset(self, cfg: SceneConfig) -> None:
        self.apply_config(cfg)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:6] = HOME_Q
        self.d.qpos[5] = JAW_OPEN
        for i in range(3):
            a = self.cube_qadr[i]
            self.d.qpos[a:a + 3] = [cfg.cube_xy[i][0], cfg.cube_xy[i][1], CUBE_HALF + 0.0005]
            self.d.qpos[a + 3:a + 7] = yaw_quat(cfg.cube_yaw[i])
        for w in self.weld_ids:
            self.d.eq_active[w] = 0
        self.ctrl = self.d.qpos[:6].copy()
        self.d.ctrl[:] = self.ctrl
        self._hist = [self.ctrl.copy()] * 3
        mujoco.mj_forward(self.m, self.d)
        self.events = {"collision": 0, "estop": 0}
        self.contact_forces, self.contact_link, self.contact_load, self.contact_kind = [], [], [], []
        self._noise_rng = np.random.default_rng(cfg.seed + 12345)
        if self.webcam:
            self._new_looks(cfg.seed)
        # settle cubes
        for _ in range(100):
            mujoco.mj_step(self.m, self.d)

    # ------------------------------------------------------------------ stepping
    def step(self, target: np.ndarray) -> dict:
        """Apply one control step (``1/control_hz`` s) towards joint target ``target`` (6,)."""
        self.ctrl = np.asarray(target, float).copy()
        act = self.ctrl - self.q_offset
        if self.latency_sub:
            self._hist = [self._hist[1], self._hist[2], act]
            k0 = 0                          # substeps that still run the older targets
            for back in (2, 1):
                n = int(np.clip(self.latency_sub - (back - 1) * self.n_sub, 0, self.n_sub)) - k0
                if n > 0:
                    self.d.ctrl[:] = self._hist[2 - back]
                    mujoco.mj_step(self.m, self.d, n)
                    k0 += n
            self.d.ctrl[:] = act
            if self.n_sub > k0:
                mujoco.mj_step(self.m, self.d, self.n_sub - k0)
        else:
            self.d.ctrl[:] = act
            mujoco.mj_step(self.m, self.d, self.n_sub)
        if self.simplified_grasp:
            self._update_welds()
        collision = self.arm_collision()
        if collision:
            self.events["collision"] += 1
            self.record_contact()                 # v5 safety taxonomy: read-only, never changes the physics
        return {"collision": collision}

    def contacts(self) -> list[tuple[int, int]]:
        d = self.d
        return [(int(d.contact[k].geom1), int(d.contact[k].geom2)) for k in range(d.ncon)]

    def arm_collision(self) -> bool:
        """True if any non-jaw arm geom touches the table, a bin, or a cube, or the jaw hits a bin wall."""
        for g1, g2 in self.contacts():
            for a, b in ((g1, g2), (g2, g1)):
                if self.arm_geom[a] and not self.arm_geom[b]:
                    if not self.jaw_geom[a]:
                        return True
                    if self.bin_geom[b] and self.d.site_xpos[self.site_grasp][2] > 0.0:
                        # jaw on a bin wall (not on the cube/table): count as collision
                        return True
        return False

    def arm_contact_info(self) -> tuple[float, bool, float]:
        """(largest normal force in N, a non-finger link is in contact, largest arm-joint servo load as a fraction of its
        torque limit) for the contacts that :meth:`arm_collision` counts. The load is what the real arm's force supervisor sees."""
        d, f6, best, link = self.d, np.zeros(6), 0.0, False
        self._kind = "?"
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if self.arm_geom[a] and not self.arm_geom[b] and (not self.jaw_geom[a] or self.bin_geom[b]):
                    mujoco.mj_contactForce(self.m, d, k, f6)
                    if abs(float(f6[0])) >= best:
                        part = "finger" if self.jaw_geom[a] else (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[a])) or "link")
                        obj = "bin" if self.bin_geom[b] else "table" if b == self.table_gid else "cube" if b in self._cube_gids() else "other"
                        self._kind = f"{part}-{obj}"
                    best = max(best, abs(float(f6[0])))
                    link |= not bool(self.jaw_geom[a])
        lim = np.abs(self.m.actuator_forcerange[:5, 1])          # arm joints; the gripper is saturated whenever it squeezes
        load = float(np.max(np.abs(d.actuator_force[:5]) / np.maximum(lim, 1e-9)))
        return best, link, load

    def record_contact(self) -> None:
        f, link, load = self.arm_contact_info()
        self.contact_forces.append(f)
        self.contact_link.append(link)
        self.contact_load.append(load)
        self.contact_kind.append(self._kind)

    def _cube_gids(self) -> set:
        return set(self.cube_gids)

    def jaw_contacts(self, i: int) -> tuple[bool, bool]:
        """(fixed jaw touches cube i, moving jaw touches cube i)."""
        f = mv = False
        cg = self.cube_gids[i]
        for g1, g2 in self.contacts():
            other = g2 if g1 == cg else g1 if g2 == cg else None
            if other is None:
                continue
            b = self.m.geom_bodyid[other]
            f |= b == self.fixed_jaw_bid
            mv |= b == self.moving_jaw_bid
        return f, mv

    CONTACT_TYPES = ("none", "cube", "bin_wall", "table")

    def jaw_contact_type(self) -> int:
        """What the gripper's finger pads touch (index into CONTACT_TYPES; cube > bin wall > table > none).

        Label for the v2 proprioceptive-touch head: a jaw stopped by a bin wall must not be read as a held cube.
        """
        cube_g = set(self.cube_gids)
        best = 0
        for g1, g2 in self.contacts():
            for a, b in ((g1, g2), (g2, g1)):
                if not self.jaw_geom[a] or self.arm_geom[b]:
                    continue
                t = 1 if b in cube_g else 2 if self.bin_geom[b] else 3 if b == self.table_gid else 0
                if t and (best == 0 or t < best):
                    best = t
        return best

    def actuator_force(self) -> np.ndarray:
        """Actuator forces (N*m) of the 6 servos — the simulated counterpart of STS3215 'present load'."""
        return self.d.actuator_force[:6].copy()

    def _update_welds(self) -> None:
        """Simplified grasp: weld a cube to the jaw while the gripper is closed on it."""
        closing = self.ctrl[5] < 0.1
        for i, w in enumerate(self.weld_ids):
            if self.d.eq_active[w]:
                if not closing:
                    self.d.eq_active[w] = 0
                continue
            if closing:
                f, mv = self.jaw_contacts(i)
                if f and mv:
                    self._activate_weld(i)

    def _activate_weld(self, i: int) -> None:
        m, d = self.m, self.d
        w = self.weld_ids[i]
        p1, q1 = d.xpos[self.fixed_jaw_bid], d.xquat[self.fixed_jaw_bid]
        p2, q2 = d.xpos[self.cube_bids[i]], d.xquat[self.cube_bids[i]]
        q1i = np.zeros(4)
        mujoco.mju_negQuat(q1i, q1)
        rel_p = np.zeros(3)
        mujoco.mju_rotVecQuat(rel_p, p2 - p1, q1i)
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, q1i, q2)
        # eq_data: anchor(3) relpos(3) relquat(4) torquescale(1); relpose maps body2 in body1 frame
        m.eq_data[w, 0:3] = 0.0
        m.eq_data[w, 3:6] = rel_p
        m.eq_data[w, 6:10] = rel_q
        m.eq_data[w, 10] = 1.0
        d.eq_active[w] = 1

    # ------------------------------------------------------------------ state
    def joints(self) -> np.ndarray:
        """Measured joints (encoder zero error included when domain randomisation is on)."""
        return self.d.qpos[:6] + self.q_offset

    def base_pose(self) -> tuple[np.ndarray, float]:
        """Ground-truth base pose (world): position (3,), yaw."""
        return self.m.body_pos[self.base_bid].copy(), float(self.cfg.base[2])

    def world_to_base(self, p: np.ndarray, base_xyyaw=None) -> np.ndarray:
        bx, by, byaw = self.cfg.base if base_xyyaw is None else base_xyyaw
        p = np.asarray(p, float)
        c, s = math.cos(byaw), math.sin(byaw)
        dx, dy = p[..., 0] - bx, p[..., 1] - by
        out = np.stack([c * dx + s * dy, -s * dx + c * dy, p[..., 2]], axis=-1)
        return out

    def base_to_world(self, p: np.ndarray, base_xyyaw=None) -> np.ndarray:
        bx, by, byaw = self.cfg.base if base_xyyaw is None else base_xyyaw
        p = np.asarray(p, float)
        c, s = math.cos(byaw), math.sin(byaw)
        return np.stack([bx + c * p[..., 0] - s * p[..., 1], by + s * p[..., 0] + c * p[..., 1], p[..., 2]], axis=-1)

    def cube_pos(self) -> np.ndarray:
        return np.array([self.d.xpos[b] for b in self.cube_bids])

    def cube_yaw(self) -> np.ndarray:
        return np.array([quat_yaw(self.d.xquat[b]) for b in self.cube_bids])

    def bin_xy(self) -> np.ndarray:
        return np.array([self.m.body_pos[b][:2] for b in self.bin_bids])

    def grasp_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.site_grasp].copy()

    def held(self) -> np.ndarray:
        out = np.zeros(3, bool)
        for i in range(3):
            if self.simplified_grasp:
                out[i] = bool(self.d.eq_active[self.weld_ids[i]])
            else:
                f, mv = self.jaw_contacts(i)
                out[i] = f and mv
        return out

    def in_bin(self) -> np.ndarray:
        """in_bin[i, j]: cube i rests inside bin j (not held)."""
        cp = self.cube_pos()
        bx = self.bin_xy()
        held = self.held()
        out = np.zeros((3, 3), bool)
        for i in range(3):
            for j in range(3):
                dx = np.abs(cp[i, :2] - bx[j])
                if STRICT_SORTED:
                    out[i, j] = (dx < SORT_FOOTPRINT).all() and cp[i, 2] < SORT_MAX_Z and not held[i]
                else:
                    out[i, j] = (dx < BIN_HALF_INNER).all() and cp[i, 2] < 0.045 and not held[i]
        return out

    def sorted_mask(self) -> np.ndarray:
        ib = self.in_bin()
        return np.array([ib[i, i] for i in range(3)])

    def gt_state(self) -> dict:
        """Ground-truth task state in the WORLD frame (labelling/eval only)."""
        return dict(joints=self.joints(), cube_pos=self.cube_pos(), cube_yaw=self.cube_yaw(), bin_xy=self.bin_xy(),
                    held=self.held(), in_bin=self.in_bin(), grasp_pos=self.grasp_pos(), time=float(self.d.time))

    # ------------------------------------------------------------------ snapshots
    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def snapshot(self) -> dict:
        n = mujoco.mj_stateSize(self.m, self._SPEC)
        s = np.zeros(n)
        mujoco.mj_getState(self.m, self.d, s, self._SPEC)
        return dict(state=s, ctrl=self.ctrl.copy(), eq_data=self.m.eq_data.copy(), events=dict(self.events),
                    hist=list(self._hist), n_cf=len(self.contact_forces))

    def restore(self, snap: dict) -> None:
        mujoco.mj_setState(self.m, self.d, snap["state"], self._SPEC)
        self.m.eq_data[:] = snap["eq_data"]
        self.ctrl = snap["ctrl"].copy()
        self.events = dict(snap["events"])
        n = snap.get("n_cf", len(self.contact_forces))
        del self.contact_forces[n:], self.contact_link[n:], self.contact_load[n:], self.contact_kind[n:]
        self._hist = list(snap.get("hist", self._hist))
        mujoco.mj_forward(self.m, self.d)

    # ------------------------------------------------------------------ rendering
    def _renderer(self, h: int, w: int, depth: bool = False) -> mujoco.Renderer:
        """One GL context per (size, depth) — each costs ~200 MB of committed memory."""
        key = (h, w, depth)
        if key not in self._renderers:
            r = mujoco.Renderer(self.m, h, w)
            if depth:
                r.enable_depth_rendering()
            self._renderers[key] = r
        return self._renderers[key]

    def render(self, camera: str = "overhead", w: int = 640, h: int = 480, depth: bool = False, scene_cb=None) -> np.ndarray:
        if not depth and (w, h) in ((128, 96), (160, 120), (320, 240)) and (w, h) != (320, 240) and camera == "overhead":
            # small dataset frames: downsample the full-size render instead of opening another GL context
            import cv2
            return cv2.resize(self.render(camera, 640, 480, scene_cb=scene_cb), (w, h), interpolation=cv2.INTER_AREA)
        r = self._renderer(h, w, depth)
        r.update_scene(self.d, camera=camera)
        if scene_cb is not None and not depth:
            scene_cb(r.scene)
        return r.render()

    def observe_camera(self, w: int = 640, h: int = 480, noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Overhead RGB + metric depth as the robot sees them (with sensor noise: depth 1.5 mm, RGB 3/255).

        v4: a webcam picture and no depth (``want_depth`` adds a depth picture for debugging)."""
        if self.webcam:
            depth = None
            if self.want_depth:
                s = self.specs["overhead"]
                z = self.lens["overhead"](self.render("overhead", s.w, s.h, depth=True))
                depth = z + self._noise_rng.normal(0, 0.0015, z.shape).astype(np.float32)
            return self._photo("overhead"), depth
        rgb = self.render("overhead", w, h)
        depth = self.render("overhead", w, h, depth=True)
        if self.rgb_gain is not None:
            rgb = np.clip(rgb * self.rgb_gain, 0, 255).astype(np.uint8)
        if noise:
            rgb, depth = self._sensor_noise(rgb, depth)
        return rgb, depth

    _NOISE_PAD = 64
    _noise_bank: dict = {}

    def _sensor_noise(self, rgb: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian sensor noise (RGB sigma 3/255, depth 1.5 mm) from a fixed noise bank read at a random offset.

        v2 drew 1.2 M fresh normals per frame (22 ms). The bank gives the same per-pixel distribution (for integer
        images ``trunc(clip(rgb + n))`` equals the saturated ``rgb + floor(n)``) in under 2 ms.
        """
        import cv2
        h, w = depth.shape
        key, pad = (h, w), self._NOISE_PAD
        if key not in Scene._noise_bank:
            r = np.random.default_rng(20261215)
            Scene._noise_bank[key] = (np.floor(r.normal(0, 3.0, (h + pad, w + pad, 3))).astype(np.int16),
                                      r.normal(0, 0.0015, (h + pad, w + pad)).astype(np.float32))
        nrgb, nd = Scene._noise_bank[key]
        a, b, c, d = self._noise_rng.integers(0, pad, 4)
        return (cv2.add(rgb, nrgb[a:a + h, b:b + w], dtype=cv2.CV_8U),
                cv2.add(depth.astype(np.float32), nd[c:c + h, d:d + w]))

    def camera_params(self, camera: str = "overhead", w: int = 640, h: int = 480) -> dict:
        """Intrinsics + extrinsics (world <- camera) of a fixed camera."""
        if self.cam_override is not None and camera == "overhead":      # calibrated pose (residual error stays hidden)
            return dict(self.cam_override)
        cid = self.m.camera(camera).id
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)      # camera poses are computed here, not in mj_kinematics
        if self.webcam and camera == "overhead" and (w, h) == (640, 480):
            return self.specs["overhead"].params(self.d.cam_xpos[cid], self.d.cam_xmat[cid].reshape(3, 3))
        fovy = math.radians(self.m.cam_fovy[cid])
        f = 0.5 * h / math.tan(fovy / 2)
        return dict(fx=f, fy=f, cx=w / 2, cy=h / 2, pos=self.d.cam_xpos[cid].copy(),
                    R=self.d.cam_xmat[cid].reshape(3, 3).copy(), w=w, h=h)

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()


# ---------------------------------------------------------------------- reachability
from visor.control.primitives import CARRY_Z, GRASP_Z, HOVER_Z, PLACE_Z  # noqa: E402


def make_reach_check(scene: "Scene"):
    """Returns ``check(cfg) -> bool``: every cube and bin pose needed for sorting is IK-reachable top-down."""

    def check(cfg: SceneConfig) -> bool:
        ik = scene.ik
        bx, by, byaw = cfg.base
        to_b = lambda x, y: scene.world_to_base(np.array([x, y, 0.0]), cfg.base)[:2]
        for i in range(3):
            x, y = to_b(*cfg.cube_xy[i])
            bins_b = [to_b(*cfg.bin_xy[j]) for j in range(3)]
            others = [to_b(*cfg.cube_xy[j]) for j in range(3) if j != i]
            yaw = ik.clear_yaw(np.array([x, y]), cfg.cube_yaw[i] - byaw, bins_b, others)
            for z in (GRASP_Z, HOVER_Z):
                _, e, ok = ik.solve_robust(np.array([x, y, z]), yaw, None, allow_tilt=False)
                if not ok:
                    return False
        for j in range(3):
            x, y = to_b(*cfg.bin_xy[j])
            for z in (PLACE_Z, CARRY_Z):
                yaw = ik.natural_yaw(np.array([x, y]))
                _, e, ok = ik.solve_robust(np.array([x, y, z]), yaw, None, allow_tilt=False)
                if not ok:
                    return False
        return True

    return check
