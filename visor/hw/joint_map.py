"""Single source of truth: simulation joint radians <-> LeRobot SO-101 follower values.

LeRobot (``SOFollower``, ``use_degrees=True``) reports the 5 arm joints in DEGREES, zero = middle of the calibrated
range — the same zero/sign convention as TheRobotStudio's ``so101_new_calib`` MJCF the twin is built from — and the
gripper in RANGE_0_100 (0 = calibrated minimum = closed, 100 = calibrated maximum = open).

Per joint: ``rad = sign * radians(deg) + offset_rad``. The gripper maps linearly between ``gripper_closed_rad`` (0 %)
and ``gripper_open_rad`` (100 %). Signs/offsets come from ``calib/joint_map.yaml`` (written by
``scripts/hw_calibrate.py joints``); the defaults are the identity mapping implied by the shared convention.
Limits are the twin's joint ranges shrunk by a safety margin (3 deg by default).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

LEROBOT_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# twin joint ranges (rad), from assets/so101/so101_visor.xml
SIM_RANGES = np.array([[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806],
                       [-2.74385, 2.84121], [-0.17453, 1.74533]])


@dataclass
class JointMap:
    sign: np.ndarray = field(default_factory=lambda: np.ones(5))
    offset_rad: np.ndarray = field(default_factory=lambda: np.zeros(5))
    gripper_closed_rad: float = float(SIM_RANGES[5, 0])
    gripper_open_rad: float = float(SIM_RANGES[5, 1])
    margin_rad: float = math.radians(3.0)

    # ------------------------------------------------------------------ io
    @staticmethod
    def load(path: str | Path = "calib/joint_map.yaml") -> "JointMap":
        p = Path(path)
        if not p.exists():
            return JointMap()
        d = yaml.safe_load(open(p, encoding="utf-8")) or {}
        ref = d.get("measured_with")              # offsets belong to one LeRobot calibration: void after a new one
        if ref:
            c = Path(ref["file"]).expanduser()
            now = {m: v["homing_offset"] for m, v in json.loads(c.read_text(encoding="utf-8")).items()} if c.exists() else None
            if now != ref["homing_offset"]:
                print(f"[joint_map] the arm was calibrated again: offsets in {p} no longer apply and are ignored")
                d["offset_deg"] = [0] * 5
        return JointMap(sign=np.asarray(d.get("sign", [1] * 5), float),
                        offset_rad=np.radians(np.asarray(d.get("offset_deg", [0] * 5), float)),
                        gripper_closed_rad=float(d.get("gripper_closed_rad", SIM_RANGES[5, 0])),
                        gripper_open_rad=float(d.get("gripper_open_rad", SIM_RANGES[5, 1])),
                        margin_rad=math.radians(float(d.get("margin_deg", 3.0))))

    def save(self, path: str | Path = "calib/joint_map.yaml", note: str = "") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        d = dict(sign=self.sign.astype(int).tolist(), offset_deg=np.degrees(self.offset_rad).round(3).tolist(),
                 gripper_closed_rad=round(self.gripper_closed_rad, 5), gripper_open_rad=round(self.gripper_open_rad, 5),
                 margin_deg=round(math.degrees(self.margin_rad), 3), motors=list(LEROBOT_MOTORS), note=note)
        yaml.safe_dump(d, open(path, "w", encoding="utf-8"), sort_keys=False)

    # ------------------------------------------------------------------ limits
    @property
    def limits_rad(self) -> np.ndarray:
        """(6,2) safe joint limits in sim radians (twin range shrunk by the margin; gripper by 1/3 of it)."""
        lim = SIM_RANGES.copy()
        lim[:5, 0] += self.margin_rad
        lim[:5, 1] -= self.margin_rad
        lim[5, 0] = max(lim[5, 0], min(self.gripper_closed_rad, self.gripper_open_rad)) + self.margin_rad / 3
        lim[5, 1] = min(lim[5, 1], max(self.gripper_closed_rad, self.gripper_open_rad)) - self.margin_rad / 3
        return lim

    def clip(self, q_rad: np.ndarray) -> np.ndarray:
        lim = self.limits_rad
        return np.clip(np.asarray(q_rad, float), lim[:, 0], lim[:, 1])

    # ------------------------------------------------------------------ conversion
    def to_lerobot(self, q_rad: np.ndarray) -> dict[str, float]:
        """Sim radians (6,) -> LeRobot action dict ``{"<motor>.pos": value}`` (degrees / gripper %)."""
        q = np.asarray(q_rad, float)
        deg = np.degrees((q[:5] - self.offset_rad) / self.sign)
        span = self.gripper_open_rad - self.gripper_closed_rad
        pct = float(np.clip((q[5] - self.gripper_closed_rad) / span * 100.0, 0.0, 100.0))
        out = {f"{m}.pos": float(v) for m, v in zip(LEROBOT_MOTORS[:5], deg)}
        out["gripper.pos"] = pct
        return out

    def from_lerobot(self, values: dict[str, float]) -> np.ndarray:
        """LeRobot observation dict (keys ``<motor>.pos`` or ``<motor>``) -> sim radians (6,)."""
        def get(m):
            return float(values[f"{m}.pos"] if f"{m}.pos" in values else values[m])
        deg = np.array([get(m) for m in LEROBOT_MOTORS[:5]])
        q = self.sign * np.radians(deg) + self.offset_rad
        lo, hi = SIM_RANGES[4]                    # wrist roll turns all the way round: the turn that fits the twin
        q[4] = (lo + hi) / 2 + (q[4] - (lo + hi) / 2 + math.pi) % (2 * math.pi) - math.pi
        pct = get("gripper")
        g = self.gripper_closed_rad + pct / 100.0 * (self.gripper_open_rad - self.gripper_closed_rad)
        return np.r_[q, g]

    def vel_from_lerobot(self, deg_per_s: np.ndarray) -> np.ndarray:
        """Arm joint velocities deg/s (5,) + gripper %/s -> rad/s (6,)."""
        v = np.asarray(deg_per_s, float)
        out = np.zeros(6)
        out[:5] = self.sign * np.radians(v[:5])
        out[5] = v[5] / 100.0 * (self.gripper_open_rad - self.gripper_closed_rad) if len(v) > 5 else 0.0
        return out
