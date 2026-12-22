"""Force supervisor on Mock hardware: calibrated per-pose baseline, no hold in free motion, hold on a push, torque off
after repeated holds."""
import numpy as np
import pytest

from visor.safety.force import ForceConfig, calibrate, calibration_poses, features, fit_baseline, free_space
from visor.safety.guard import SafetyGuard


@pytest.fixture(scope="module")
def setup():
    from visor.hw.factory import make_mock_backend
    be = make_mock_backend(seed=5, cam_params="nominal", with_depth=False)
    safe = lambda q: be.safety.geofence(q) is None and free_space(be.ik, q)
    base = calibrate(be, n=30)
    return be, base, safe


def test_features_fit_gravity_exactly():
    rng = np.random.default_rng(0)
    Q = rng.uniform(-1, 1, (60, 6))
    W = rng.normal(0, 0.2, (15, 6))
    L = features(Q) @ W + rng.normal(0, 0.005, (60, 6))
    b = fit_baseline(Q, L)
    assert np.abs(b.predict(Q) - L).max() < 0.03
    assert all(t >= 0.08 for t in b.threshold)


def test_baseline_explains_gravity(setup):
    be, base, safe = setup
    assert base.n_poses >= 20
    # the shoulder carries gravity: its spread around the baseline must be far below its load range
    assert max(base.sigma[:5]) < 0.03, base.sigma


def _drive(be, guard, q_to, n=30, push=None):
    q0 = be.joints()
    out = []
    for k in range(1, n + 1):
        if push is not None and k == n // 3:
            be.world.scene.d.xfrc_applied[push[0], :3] = push[1]
        be.step(q0 + (q_to - q0) * min(1.0, k / (0.6 * n)))
        out += [e for e in be.guard.events]
    be.world.scene.d.xfrc_applied[:] = 0
    return out


def test_free_motion_never_holds_and_push_holds(setup):
    be, base, safe = setup
    be.safety.connect(); be.safety.state = "ok"; be.safety.reset(be.joints())
    g = SafetyGuard(be.safety, "trial", force=base)
    be.guard = g
    try:
        poses = [q for q in calibration_poses(80, seed=99) if safe(q)][:10]
        for q in poses:                                     # fresh poses, moving at the trial profile's speed
            _drive(be, g, q)
        assert g.counts["safety_hold"] == 0 and g.force.state == "ok", g.events
        # someone pushes the forearm down with ~20 N
        bid = be.world.scene.m.body("lower_arm").id
        _drive(be, g, poses[0], push=(bid, np.array([0, 0, -20.0])))
        assert g.counts["safety_hold"] >= 1 and any(e["kind"] == "force_hold" for e in g.events)
        assert be.safety.state == "hold"
        # the push is gone: the hold releases itself after 1 s free
        q = be.joints()
        for _ in range(40):
            be.step(q)
        assert be.safety.state == "ok" and g.force.state == "ok"
    finally:
        be.guard = None


def test_repeated_holds_switch_torque_off(setup):
    be, base, safe = setup
    be.safety.connect(); be.safety.state = "ok"; be.safety.reset(be.joints())
    g = SafetyGuard(be.safety, "trial", force=base)
    g.force.cfg = ForceConfig(max_holds=3, window_s=60, resume_s=0.3)
    be.guard = g
    try:
        bid = be.world.scene.m.body("lower_arm").id
        q = be.joints()
        for rep in range(3):
            be.world.scene.d.xfrc_applied[bid, :3] = [0, 0, -25.0]
            for _ in range(10):
                be.step(q)
            be.world.scene.d.xfrc_applied[:] = 0
            for _ in range(15):
                be.step(q)
        assert g.counts["auto_hard_stop"] == 1 and not be.world.torque_enabled
        assert be.safety.state == "stopped"
    finally:
        be.world.scene.d.xfrc_applied[:] = 0
        be.guard = None
