"""Episode recording on hardware (real arm or Mock standing in for it): only what the real rig can measure.

Same per-control-step format as the sim episodes (``visor.data.onpolicy.StepRecorder``) so the same dataset code
trains on it, but every field comes from the robot interface and perception, never from a simulator:
joints / velocities / servo load from the encoders and the STS3215 load register, gripper position from forward
kinematics, cube poses / held / in-bin from the last perception (``agent.last_obs``), bins and base pose from
calibration. ``jaw_contact`` is unknown on hardware (-1) and ``collision`` is the safety layer's detection.
"""
from __future__ import annotations

import numpy as np

from visor.hw.backend import STALL_TORQUE_NM


class RealStepRecorder:
    real = True     # the agent passes itself (not the simulator) to before()

    def __init__(self):
        self.rec = {k: [] for k in ["time", "q", "target", "cube_pos", "cube_yaw", "held", "in_bin", "collision",
                                    "grasp_pos", "jaw_cmd", "qvel", "act_force", "jaw_contact"]}

    def before(self, agent) -> None:
        st = agent.sc.robot_state()
        obs = getattr(agent, "last_obs", None)
        r = self.rec
        q = np.asarray(st.q, float)
        r["time"].append(float(st.t))
        r["q"].append(q)
        if obs is not None:
            r["cube_pos"].append(np.asarray(obs.cube_pos, float))
            r["cube_yaw"].append(np.asarray(obs.cube_yaw, float))
            r["held"].append(np.asarray(obs.held, bool))
            r["in_bin"].append(np.asarray(obs.in_bin, bool))
        else:
            r["cube_pos"].append(np.full((3, 3), np.nan))
            r["cube_yaw"].append(np.zeros(3))
            r["held"].append(np.zeros(3, bool))
            r["in_bin"].append(np.zeros((3, 3), bool))
        r["grasp_pos"].append(agent.sc.ik.fk(q[:5])[0])
        r["jaw_cmd"].append(float(agent.sc.ctrl[5]))
        r["qvel"].append(np.asarray(st.qd, float))
        r["act_force"].append(np.asarray(st.load, float) * STALL_TORQUE_NM)
        r["jaw_contact"].append(-1)
        self._agent = agent

    def after(self, target, info) -> None:
        self.rec["target"].append(np.asarray(target, float))
        self.rec["collision"].append(bool(info.get("collision", False)))

    def arrays(self, agent) -> dict:
        self.before(agent)
        out = {k: np.array(v) for k, v in self.rec.items()}
        # fill steps before the first perception with the first perceived cube state
        cp = out["cube_pos"]
        ok = np.flatnonzero(~np.isnan(cp).any((1, 2)))
        if len(ok):
            cp[:ok[0]] = cp[ok[0]]
        return out
