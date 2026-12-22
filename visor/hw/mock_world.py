"""The hidden "real world" behind the Mock hardware backend.

A :class:`MockWorld` is a separate MuJoCo :class:`~visor.sim.scene.Scene` whose physics differs from the planner's
twin by configurable sim-to-real gaps (actuator gains, damping, friction, armature, encoder offsets, command latency,
backlash, sensor noise, camera pose). :class:`~visor.hw.robot.MockRobot` and :class:`~visor.hw.camera.MockCamera`
both read this world, so the whole real-arm code path can be exercised without hardware. Ground truth stays inside
the world (``world.scene``) and is used only for scoring/tests, never by the agent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from visor.sim.scene import Scene


@dataclass
class Gaps:
    """Hidden differences between the twin and the (mock) real arm. All zeros/ones = a perfect twin."""
    latency_s: float = 0.0                         # command -> actuator delay
    pos_noise_rad: float = 0.0                     # encoder read noise (std)
    backlash_rad: float = 0.0                      # total play per joint (hysteresis on the actuator target)
    joint_offset_rad: list = field(default_factory=lambda: [0.0] * 6)   # encoder zero offsets
    kp_scale: list = field(default_factory=lambda: [1.0] * 6)
    damping_scale: list = field(default_factory=lambda: [1.0] * 6)
    friction_scale: list = field(default_factory=lambda: [1.0] * 6)
    armature_scale: list = field(default_factory=lambda: [1.0] * 6)
    cam_shift_m: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # true camera position minus nominal
    cam_rot_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # true camera rotation (roll, pitch, yaw)
    fovy_scale: float = 1.0                        # true vertical field of view / nominal (focal-length error)
    rgb_noise: float = 3.0
    blur_px: float = 0.0
    color_gain: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    wrist_shift_m: list = field(default_factory=lambda: [0.0, 0.0, 0.0])   # v4: wrist camera vs the CAD mount
    wrist_rot_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    wrist_fov_scale: float = 1.0
    look_seed: int = -1                            # v4: webcam appearance (visor.cameras.Look); -1 = neutral

    @staticmethod
    def random(rng: np.random.Generator, level: float = 1.0) -> "Gaps":
        """Randomized gaps of the size expected between a CAD twin and a printed SO-101 (scaled by ``level``)."""
        L = level
        return Gaps(latency_s=float(rng.uniform(0.02, 0.06) * L), pos_noise_rad=0.0015 * L,
                    backlash_rad=float(rng.uniform(0.004, 0.012) * L),
                    joint_offset_rad=(rng.uniform(-1, 1, 6) * np.radians(1.5) * L).round(5).tolist(),
                    kp_scale=(1 + rng.uniform(-0.2, 0.2, 6) * L).round(4).tolist(),
                    damping_scale=(1 + rng.uniform(-0.3, 0.3, 6) * L).round(4).tolist(),
                    friction_scale=(1 + rng.uniform(-0.4, 0.4, 6) * L).round(4).tolist(),
                    armature_scale=(1 + rng.uniform(-0.2, 0.2, 6) * L).round(4).tolist(),
                    cam_shift_m=(rng.uniform(-0.01, 0.01, 3) * L).round(5).tolist(),
                    cam_rot_deg=(rng.uniform(-2, 2, 3) * L).round(3).tolist(),
                    fovy_scale=float(round(1 + rng.uniform(-0.02, 0.02) * L, 4)),
                    rgb_noise=3.0 + 2.0 * L, blur_px=float(rng.uniform(0, 1.0) * L),
                    color_gain=(1 + rng.uniform(-0.08, 0.08, 3) * L).round(4).tolist(),
                    wrist_shift_m=(rng.uniform(-0.0015, 0.0015, 3) * L).round(5).tolist(),
                    wrist_rot_deg=(rng.uniform(-1.5, 1.5, 3) * L).round(3).tolist(),
                    wrist_fov_scale=float(round(1 + rng.uniform(-0.02, 0.02) * L, 4)),
                    look_seed=int(rng.integers(1, 2 ** 31 - 1)) if L > 0 else -1)

    def to_dict(self) -> dict:
        return asdict(self)


class MockWorld:
    """Physics + rendering of the mock real world (lock-step: time only advances in :meth:`advance`)."""

    def __init__(self, gaps: Gaps | None = None, scene: Scene | None = None, seed: int = 0):
        self.scene = scene or Scene()
        self.gaps = gaps or Gaps()
        self.rng = np.random.default_rng(seed)
        m = self.scene.m
        self._nominal = dict(gain=m.actuator_gainprm[:6, 0].copy(), bias=m.actuator_biasprm[:6, :3].copy(),
                             damping=m.dof_damping[:6].copy(), friction=m.dof_frictionloss[:6].copy(),
                             armature=m.dof_armature[:6].copy(), cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(),
                             cam_fovy=m.cam_fovy.copy())
        self.torque_enabled = True
        self._queue: list[tuple[float, np.ndarray]] = []   # (apply_time, actuator target)
        self._applied = self.scene.ctrl.copy()
        self._last_dir = np.zeros(6)
        self.apply_gaps(self.gaps)

    # ------------------------------------------------------------------ parameters
    def apply_gaps(self, g: Gaps) -> None:
        self.gaps = g
        m, n = self.scene.m, self._nominal
        kp = n["gain"] * np.asarray(g.kp_scale)
        m.actuator_gainprm[:6, 0] = kp
        m.actuator_biasprm[:6, 1] = -kp
        m.actuator_biasprm[:6, 2] = n["bias"][:, 2] * np.asarray(g.damping_scale)
        m.dof_damping[:6] = n["damping"] * np.asarray(g.damping_scale)
        m.dof_frictionloss[:6] = n["friction"] * np.asarray(g.friction_scale)
        m.dof_armature[:6] = n["armature"] * np.asarray(g.armature_scale)
        self.set_camera_gap(g.cam_shift_m, g.cam_rot_deg)
        cid = m.camera("overhead").id
        m.cam_fovy[cid] = n["cam_fovy"][cid] * float(getattr(g, "fovy_scale", 1.0))
        if self.scene.webcam:
            self._webcam_gaps(g, n)
        if not self.torque_enabled:
            self._torque_gains(False)

    def _webcam_gaps(self, g: Gaps, n: dict) -> None:
        """v4: hidden pose error of the wrist camera on its mount and the look of both webcams."""
        from visor.cameras import Look
        sc, m = self.scene, self.scene.m
        w = m.camera("wrist_cam").id
        dR, q, out = np.zeros(9), np.zeros(4), np.zeros(4)
        mujoco.mju_quat2Mat(dR, n["cam_quat"][w])
        m.cam_pos[w] = n["cam_pos"][w] + dR.reshape(3, 3) @ np.asarray(g.wrist_shift_m, float)
        mujoco.mju_euler2Quat(q, np.radians(np.asarray(g.wrist_rot_deg, float)), "xyz")
        mujoco.mju_mulQuat(out, n["cam_quat"][w], q)
        m.cam_quat[w] = out
        m.cam_fovy[w] = n["cam_fovy"][w] * g.wrist_fov_scale
        if g.look_seed < 0:
            sc.looks = None
            return
        r = np.random.default_rng(g.look_seed)
        sc.looks = dict(overhead=Look.random(r, 1.0), wrist=Look.random(r, 1.0, wrist=True))
        for k, s in sc.sensor.items():
            s.set_look(sc.looks[k])

    def set_actuator_params(self, kp: np.ndarray, damping: np.ndarray, friction: np.ndarray, armature: np.ndarray,
                            kv: np.ndarray | None = None) -> None:
        """Absolute actuator/joint parameters (used by system identification to simulate candidate parameters)."""
        m = self.scene.m
        m.actuator_gainprm[:6, 0] = kp
        m.actuator_biasprm[:6, 1] = -np.asarray(kp)
        if kv is not None:
            m.actuator_biasprm[:6, 2] = -np.asarray(kv)
        m.dof_damping[:6] = damping
        m.dof_frictionloss[:6] = friction
        m.dof_armature[:6] = armature

    def set_camera_gap(self, shift, rot_deg) -> None:
        m, n = self.scene.m, self._nominal
        cid = m.camera("overhead").id
        m.cam_pos[cid] = n["cam_pos"][cid] + np.asarray(shift, float)
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.radians(np.asarray(rot_deg, float)), "xyz")
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, n["cam_quat"][cid], q)
        m.cam_quat[cid] = out

    def _torque_gains(self, on: bool) -> None:
        m, n = self.scene.m, self._nominal
        if on:
            kp = n["gain"] * np.asarray(self.gaps.kp_scale)
            m.actuator_gainprm[:6, 0] = kp
            m.actuator_biasprm[:6, 1] = -kp
            m.actuator_biasprm[:6, 2] = n["bias"][:, 2] * np.asarray(self.gaps.damping_scale)
        else:
            m.actuator_gainprm[:6, 0] = 0.0
            m.actuator_biasprm[:6, 1] = 0.0
            m.actuator_biasprm[:6, 2] = 0.0

    def set_torque(self, on: bool) -> None:
        self.torque_enabled = on
        self._torque_gains(on)

    # ------------------------------------------------------------------ joints (encoder frame)
    @property
    def time(self) -> float:
        return float(self.scene.d.time)

    def read_q(self) -> np.ndarray:
        """Encoder reading: true joint angle + encoder offset + noise, quantized to 4096 ticks/turn."""
        q = self.scene.d.qpos[:6] + np.asarray(self.gaps.joint_offset_rad)
        if self.gaps.pos_noise_rad > 0:
            q = q + self.rng.normal(0, self.gaps.pos_noise_rad, 6)
        tick = 2 * np.pi / 4096
        return np.round(q / tick) * tick

    def read_qd(self) -> np.ndarray:
        return self.scene.d.qvel[:6].copy()

    def command(self, q_cmd_encoder: np.ndarray) -> None:
        """Queue an encoder-frame joint target; it reaches the actuators after the hidden latency."""
        tgt = np.asarray(q_cmd_encoder, float) - np.asarray(self.gaps.joint_offset_rad)
        self._queue.append((self.time + self.gaps.latency_s, tgt))

    def advance(self, dt: float) -> None:
        """Step the world physics by ``dt`` seconds (latency queue, backlash hysteresis, collisions counted)."""
        sc = self.scene
        n = max(1, int(round(dt / sc.m.opt.timestep)))
        for _ in range(n):
            while self._queue and self._queue[0][0] <= sc.d.time + 1e-9:
                _, tgt = self._queue.pop(0)
                if self.gaps.backlash_rad > 0:
                    d = np.sign(tgt - self._applied)
                    self._last_dir = np.where(d != 0, d, self._last_dir)
                self._applied = tgt
            act = self._applied + self._last_dir * (self.gaps.backlash_rad / 2)
            if not self.torque_enabled:
                act = sc.d.qpos[:6].copy()
            sc.d.ctrl[:] = act
            mujoco.mj_step(sc.m, sc.d)
        sc.ctrl = self._applied.copy()
        if sc.arm_collision():
            sc.events["collision"] += 1
            sc.record_contact()

    def reset(self, scfg, q0: np.ndarray) -> None:
        sc = self.scene
        sc.reset(scfg)
        sc.d.qpos[:6] = q0
        sc.d.qvel[:] = 0
        sc.ctrl = np.asarray(q0, float).copy()
        sc.d.ctrl[:] = q0
        mujoco.mj_forward(sc.m, sc.d)
        self.apply_gaps(self.gaps)   # reset() restores lights/materials only; re-apply camera gap
        self._queue.clear()
        self._applied = np.asarray(q0, float).copy()
        self._last_dir = np.zeros(6)
