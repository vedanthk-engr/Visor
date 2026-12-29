"""Venue speed profiles. All stay below the RealSafety caps (1.5 rad/s, 12 rad/s^2, gripper 4 rad/s).

``demo``   conservative: for showing the arm to visitors and judges between trials, and for the first runs after
           assembly (after shadow and slow mode).
``medium`` the Medium button of Mission Control (v5.1): between the two. The motors' load limit stays that of ``demo``.
``trial``  validated: the speed the scored trials run at; equal to the planner's own chunk speed (1.4 rad/s peak), so
           nothing is clamped and the world model sees the motion it was trained on.

The active profile is shown in the app and written into every trial record (``profile`` field).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

# RealSafety's hard caps (visor.hw.safety_real.SafetyConfig defaults); every profile must stay below them
CAP_SPEED, CAP_ACCEL, CAP_GRIPPER = 1.5, 12.0, 4.0


@dataclass(frozen=True)
class SpeedProfile:
    name: str
    max_speed: float        # rad/s, arm joints
    max_accel: float        # rad/s^2
    gripper_speed: float    # rad/s
    load_limit: float       # |present load| fraction before a hold
    note: str

    def overrides(self) -> dict:
        """Keyword overrides for :class:`visor.hw.safety_real.RealSafety`."""
        return dict(max_speed=self.max_speed, max_accel=self.max_accel, gripper_speed=self.gripper_speed, load_limit=self.load_limit)

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES = {
    "demo": SpeedProfile("demo", 0.8, 6.0, 2.5, 0.75, "conservative: visitors, first runs after assembly"),
    "medium": SpeedProfile("medium", 1.1, 8.0, 3.0, 0.75, "Medium in Mission Control: 4/5 of the planned speed"),
    "trial": SpeedProfile("trial", 1.4, 10.0, 3.5, 0.85, "validated: scored trials (planner chunk speed, no clamping)"),
}


def get(name: str) -> SpeedProfile:
    if name not in PROFILES:
        raise ValueError(f"unknown speed profile {name!r}; expected one of {sorted(PROFILES)}")
    p = PROFILES[name]
    if not (p.max_speed <= CAP_SPEED and p.max_accel <= CAP_ACCEL and p.gripper_speed <= CAP_GRIPPER):
        raise ValueError(f"profile {name} exceeds the RealSafety caps")
    return p


def apply(safety, name: str) -> SpeedProfile:
    """Set a RealSafety's limits to profile ``name`` (never above its caps) and record it on the object."""
    p = get(name)
    for k, v in p.overrides().items():
        setattr(safety.cfg, k, v)
    safety.profile = p.name
    return p
