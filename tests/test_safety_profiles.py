"""Venue speed profiles stay below the RealSafety caps and are what the Mock arm actually does."""
import numpy as np
import pytest

from visor.safety import profiles


def test_profiles_below_caps():
    for n in ("demo", "trial"):
        p = profiles.get(n)
        assert p.max_speed <= profiles.CAP_SPEED and p.max_accel <= profiles.CAP_ACCEL and p.gripper_speed <= profiles.CAP_GRIPPER
    assert profiles.get("demo").max_speed < profiles.get("trial").max_speed
    with pytest.raises(ValueError):
        profiles.get("fast")


@pytest.mark.parametrize("name", ["demo", "medium", "trial"])
def test_mock_arm_respects_profile(name):
    from visor.hw.factory import make_mock_backend
    be = make_mock_backend(seed=2, cam_params="nominal", with_depth=False)
    p = profiles.apply(be.safety, name)
    assert be.safety.profile == name
    q0 = be.joints()
    sent = [be.ctrl.copy()]
    for _ in range(20):                       # ask for a 1 rad jump of the shoulder pan in one step, repeatedly
        be.step(q0 + np.r_[1.0, 0, 0, 0, 0, 0])
        sent.append(be.ctrl.copy())
    v = np.abs(np.diff(np.array(sent)[:, 0])) / 0.05
    assert v.max() <= p.max_speed + 1e-6
    assert be.safety.counts.get("clamp_speed", 0) > 0
