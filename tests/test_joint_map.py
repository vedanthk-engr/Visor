"""Stage 2: sim radians <-> LeRobot follower values (round trips, limits, gripper mapping)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw.joint_map import LEROBOT_MOTORS, SIM_RANGES, JointMap  # noqa: E402


def test_identity_round_trip():
    jm = JointMap()
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.uniform(SIM_RANGES[:, 0], SIM_RANGES[:, 1])
        act = jm.to_lerobot(q)
        assert set(act) == {f"{m}.pos" for m in LEROBOT_MOTORS}
        np.testing.assert_allclose(jm.from_lerobot(act), q, atol=1e-9)


def test_degrees_and_zero_convention():
    jm = JointMap()
    act = jm.to_lerobot(np.r_[np.radians([10, -20, 30, -40, 50]), SIM_RANGES[5, 0]])
    assert abs(act["shoulder_pan.pos"] - 10) < 1e-9 and abs(act["wrist_roll.pos"] - 50) < 1e-9
    assert act["gripper.pos"] == 0.0                     # closed = 0 %


def test_gripper_open_closed():
    jm = JointMap()
    assert jm.to_lerobot(np.r_[np.zeros(5), SIM_RANGES[5, 1]])["gripper.pos"] == 100.0
    q = jm.from_lerobot({**{f"{m}.pos": 0.0 for m in LEROBOT_MOTORS[:5]}, "gripper.pos": 50.0})
    assert abs(q[5] - SIM_RANGES[5].mean()) < 1e-9
    # out-of-range gripper commands saturate
    assert jm.to_lerobot(np.r_[np.zeros(5), 5.0])["gripper.pos"] == 100.0


def test_sign_and_offset_round_trip(tmp_path):
    jm = JointMap(sign=np.array([1, -1, 1, -1, 1.0]), offset_rad=np.radians([2, -1, 0.5, 0, -3]))
    q = np.r_[np.radians([5, 6, -7, 8, 9]), 0.3]
    np.testing.assert_allclose(jm.from_lerobot(jm.to_lerobot(q)), q, atol=1e-9)
    assert abs(jm.to_lerobot(q)["shoulder_lift.pos"] - (-(6 - (-1)))) < 1e-9
    p = tmp_path / "jm.yaml"
    jm.save(p)
    jm2 = JointMap.load(p)
    np.testing.assert_allclose(jm2.sign, jm.sign)
    np.testing.assert_allclose(jm2.offset_rad, jm.offset_rad, atol=1e-6)


def test_limits_have_margin_and_clip():
    jm = JointMap()
    lim = jm.limits_rad
    assert np.all(lim[:5, 0] >= SIM_RANGES[:5, 0] + math.radians(3) - 1e-9)
    assert np.all(lim[:5, 1] <= SIM_RANGES[:5, 1] - math.radians(3) + 1e-9)
    q = jm.clip(np.full(6, 10.0))
    assert np.all(q <= lim[:, 1] + 1e-12)


def test_offsets_are_void_after_a_new_calibration(tmp_path):
    import json
    import yaml
    cal, p = tmp_path / "arm.json", tmp_path / "jm.yaml"
    cal.write_text(json.dumps({"wrist_roll": {"homing_offset": 7}}))
    p.write_text(yaml.safe_dump(dict(offset_deg=[0, 0, 0, 0, 95], measured_with=dict(file=str(cal), homing_offset={"wrist_roll": 7}))))
    assert abs(math.degrees(JointMap.load(p).offset_rad[4]) - 95) < 1e-9
    cal.write_text(json.dumps({"wrist_roll": {"homing_offset": 8}}))
    assert JointMap.load(p).offset_rad[4] == 0


def test_wrist_roll_wraps_and_a_large_offset_blocks_torque():
    import pytest
    from visor.hw.robot import SO101Robot
    jm = JointMap(offset_rad=np.radians([0, 0, 0, 0, 95.0]))
    v = {m: 0.0 for m in LEROBOT_MOTORS}
    assert abs(math.degrees(jm.from_lerobot({**v, "wrist_roll": -5.0})[4]) - 90) < 1e-9
    assert abs(math.degrees(jm.from_lerobot({**v, "wrist_roll": 170.0})[4]) + 95) < 1e-9
    with pytest.raises(RuntimeError, match="wrist_roll"):
        SO101Robot("none", joint_map=jm).torque_on()
