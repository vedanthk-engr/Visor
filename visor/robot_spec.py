"""Robot model selection: one place for every arm-specific constant.

``VISOR_ROBOT`` (environment variable) selects the arm before any VISOR module is imported:
  so101  (default, v2)  TheRobotStudio SO-101 follower, ``new_calib`` joint zeros (= LeRobot degree mode)
  so100  (v1)           MuJoCo Menagerie SO-ARM100 — kept so the frozen v1 system can be re-run unchanged

Every module reads its constants from :data:`SPEC`; worker processes inherit the environment variable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from visor.profile import V4

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    scene_xml: Path
    arm_joints: tuple[str, ...]           # 5 arm joints (base yaw, shoulder, elbow, wrist pitch, wrist roll)
    jaw_joint: str
    arm_bodies: tuple[str, ...]           # every body of the arm (collision bookkeeping)
    fixed_jaw_body: str                   # body carrying the fixed finger (weld body for the simplified grasp)
    moving_jaw_body: str
    marker_body: str                      # wiggle-calibration marker parent body
    marker_local: tuple[float, float, float]
    home_q: np.ndarray                    # IK seed / neutral pose (6,)
    park_q: np.ndarray                    # folded out of the overhead camera's view (6,)
    jaw_open: float
    jaw_closed: float
    jaw_snap: float                       # measured jaw angle below which a jaw command counts as "closed"
    jaw_blocked: float                    # commanded closed but measured above this -> something between the fingers
    jaw_empty: float                      # commanded closed and measured below this -> closed on nothing
    ik_seeds: tuple = field(default_factory=tuple)
    tip_below_site: float = 0.0145
    pan_sign: float = 1.0                 # +1: positive base yaw turns the arm towards +x of the base frame
    place_z: float = 0.055                # grasp-site height when releasing over a bin


SO100 = RobotSpec(
    name="so100",
    scene_xml=ROOT / "assets" / "visor_scene.xml",
    arm_joints=("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"),
    jaw_joint="Jaw",
    arm_bodies=("Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"),
    fixed_jaw_body="Fixed_Jaw",
    moving_jaw_body="Moving_Jaw",
    marker_body="Wrist_Pitch_Roll",
    marker_local=(0.0, 0.03, 0.0),
    home_q=np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.0]),
    park_q=np.array([0.0, -3.149, 1.413, 0.45, -1.57, 0.42]),
    jaw_open=0.42,
    jaw_closed=-0.17,
    jaw_snap=0.3,
    jaw_blocked=-0.08,
    jaw_empty=-0.1,
    ik_seeds=((0.0, -1.57, 1.57, 1.57, -1.57), (0.0, -2.5, 2.5, 1.2, -1.57), (0.0, -1.0, 1.0, 1.5, -1.57)),
    tip_below_site=0.0145,
)

# SO-101 poses are filled in from the Stage-1 IK sweep (scripts/so101_reach_sweep.py); see DECISIONS.md.
SO101 = RobotSpec(
    name="so101",
    # v4: the one-piece wrist-camera mount and the webcam stand (scripts/build_v4_assets.py); same joints and kinematics
    scene_xml=ROOT / "assets" / ("visor_scene_so101_v4.xml" if V4 else "visor_scene_so101.xml"),
    arm_joints=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    jaw_joint="gripper",
    arm_bodies=("Base", "base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1",
                "wrist_camera_mount", "wrist_camera"),
    fixed_jaw_body="gripper",
    moving_jaw_body="moving_jaw_so101_v1",
    marker_body="wrist",
    marker_local=(0.0, 0.030, 0.0),
    home_q=np.array([0.0, -0.04, 0.0, 1.60, 1.64, 0.0]),     # top-down hover ~19 cm in front of the pan axis
    park_q=np.array([0.0, -0.555, -1.193, -0.279, 1.64, 0.45]),  # folded up and back: reaches 4 cm forward
    jaw_open=0.45,
    jaw_closed=-0.15,
    jaw_snap=0.2,               # v3: partly open grasps (0.26-0.45) count as open
    jaw_blocked=-0.05,
    jaw_empty=-0.08,
    ik_seeds=((0.0, -0.04, 0.0, 1.60, 1.64), (0.0, 0.06, 0.42, 1.09, 1.64), (0.0, 0.57, -0.34, 1.33, 1.64),
              (0.0, -0.23, 0.75, 1.06, 1.64)),
    tip_below_site=0.0144,
    pan_sign=-1.0,
    place_z=0.065,  # the SO-101 moving jaw swings ~1 cm below the site when opening: clear the 3 cm bin walls
)

SPECS = {"so100": SO100, "so101": SO101}
ACTIVE = os.environ.get("VISOR_ROBOT", "so101").lower()
if ACTIVE not in SPECS:
    raise ValueError(f"VISOR_ROBOT={ACTIVE!r}: expected one of {sorted(SPECS)}")
SPEC: RobotSpec = SPECS[ACTIVE]
