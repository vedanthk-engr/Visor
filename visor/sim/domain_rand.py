"""Domain randomisation for world-model training data (the sysID-randomised retraining that v2 left out).

Centre: the twin's nominal parameters, or the identified ones (``calib/sysid.yaml``) once a real arm has been measured.
The Mock fit in ``calib/mock/`` is deliberately NOT used as the centre: it describes one hidden Mock rig, and training
around it would leak that rig's parameters into the model that is later tested on Mock hardware.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml


@dataclass
class Domain:
    kp: list = field(default_factory=lambda: [1.0] * 6)            # actuator stiffness scale
    damping: list = field(default_factory=lambda: [1.0] * 6)
    friction: list = field(default_factory=lambda: [1.0] * 6)
    armature: list = field(default_factory=lambda: [1.0] * 6)
    cube_mass: float = 1.0
    cube_friction: float = 1.0
    latency_s: float = 0.0
    q_offset: list = field(default_factory=lambda: [0.0] * 6)      # rad
    cam_shift: list = field(default_factory=lambda: [0.0] * 3)     # m, residual after calibration
    cam_rot: list = field(default_factory=lambda: [0.0] * 3)       # deg
    rgb_gain: list = field(default_factory=lambda: [1.0] * 3)
    wrist_shift: list = field(default_factory=lambda: [0.0] * 3)   # m / deg: wrist camera against its nominal mount (v4)
    wrist_rot: list = field(default_factory=lambda: [0.0] * 3)

    @staticmethod
    def random(rng: np.random.Generator, level: float = 1.0) -> "Domain":
        u = lambda n, a: (1 + rng.uniform(-a, a, n) * level)
        return Domain(kp=u(6, .2).tolist(), damping=u(6, .2).tolist(), friction=u(6, .2).tolist(),
                      armature=u(6, .2).tolist(), cube_mass=float(u(1, .2)[0]), cube_friction=float(u(1, .2)[0]),
                      latency_s=float(rng.uniform(0, 0.1) * level),
                      q_offset=(np.radians(1.5) * rng.uniform(-1, 1, 6) * rng.uniform(0, 1) * level).tolist(),
                      cam_shift=(rng.uniform(-0.002, 0.002, 3) * level).tolist(),
                      cam_rot=(rng.uniform(-0.25, 0.25, 3) * level).tolist(), rgb_gain=u(3, .08).tolist(),
                      wrist_shift=(rng.uniform(-0.001, 0.001, 3) * level).tolist(), wrist_rot=(rng.uniform(-0.5, 0.5, 3) * level).tolist())

    def to_dict(self) -> dict:
        return asdict(self)


class DomainRandomizer:
    def __init__(self, scene, sysid: str = "calib/sysid.yaml"):
        self.sc = scene
        m = scene.m
        self.n = {k: getattr(m, k).copy() for k in ("actuator_gainprm", "actuator_biasprm", "dof_damping",
                                                     "dof_frictionloss", "dof_armature", "body_mass", "body_inertia",
                                                     "geom_friction", "cam_pos", "cam_quat")}
        self.centre = {k: np.ones(6) for k in ("kp", "damping", "friction", "armature")}
        if Path(sysid).exists():
            y = yaml.safe_load(Path(sysid).read_text(encoding="utf-8"))
            for k in self.centre:
                if f"{k}_scale" in y:
                    self.centre[k] = np.asarray(y[f"{k}_scale"], float)

    def apply(self, d: Domain | None) -> None:
        """Write domain ``d`` into the scene (``None`` restores the nominal twin)."""
        sc, m, n = self.sc, self.sc.m, self.n
        for k, v in n.items():
            getattr(m, k)[:] = v
        sc.q_offset, sc.latency_sub, sc.rgb_gain = np.zeros(6), 0, None
        if d is None:
            return
        c = self.centre
        kp, dm = np.asarray(d.kp) * c["kp"], np.asarray(d.damping) * c["damping"]
        m.actuator_gainprm[:6, 0] *= kp
        m.actuator_biasprm[:6, 1] *= kp
        m.actuator_biasprm[:6, 2] *= dm
        m.dof_damping[:6] *= dm
        m.dof_frictionloss[:6] *= np.asarray(d.friction) * c["friction"]
        m.dof_armature[:6] *= np.asarray(d.armature) * c["armature"]
        for b, g in zip(sc.cube_bids, sc.cube_gids):
            m.body_mass[b] *= d.cube_mass
            m.body_inertia[b] *= d.cube_mass
            m.geom_friction[g, 0] *= d.cube_friction
        cid = m.camera("overhead").id
        m.cam_pos[cid] += np.asarray(d.cam_shift)
        q, out = np.zeros(4), np.zeros(4)
        mujoco.mju_euler2Quat(q, np.radians(np.asarray(d.cam_rot, float)), "xyz")
        mujoco.mju_mulQuat(out, n["cam_quat"][cid], q)
        m.cam_quat[cid] = out
        if getattr(sc, "webcam", False):
            sc.wrist_mount()                     # cached from the nominal model: the error stays hidden from the agent
            wid = m.camera("wrist_cam").id
            m.cam_pos[wid] += np.asarray(d.wrist_shift)
            mujoco.mju_euler2Quat(q, np.radians(np.asarray(d.wrist_rot, float)), "xyz")
            mujoco.mju_mulQuat(out, n["cam_quat"][wid], q)
            m.cam_quat[wid] = out
        sc.q_offset = np.asarray(d.q_offset, float)
        sc.latency_sub = int(round(d.latency_s / m.opt.timestep))
        sc.rgb_gain = np.asarray(d.rgb_gain, np.float32)
