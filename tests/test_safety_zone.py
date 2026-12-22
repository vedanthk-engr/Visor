"""Exclusion zone on synthetic intrusions (sim frames, arm moving): detects hands, ignores the arm and moved cubes,
resumes only after 1 s clear + operator confirmation. Full evaluation: scripts/zone_eval.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def episode():
    from zone_eval import capture
    return capture(1, 6, seed0=1090500)[0]


def test_detection_rates(episode):
    from zone_eval import evaluate
    r = evaluate([episode], rng_seed=1, hand_every=7)
    assert r["tp_rate"] >= 0.9, r
    assert r["fp_rate"] <= 0.05, r
    assert r["ms_per_frame"]["mean"] < 15


def test_hold_resume_protocol(episode):
    from zone_eval import TONES, composite, hand_mask
    from visor.safety.zone import ZoneMonitor
    from visor.sim.scene import Scene
    fr = episode["frames"]
    mon = ZoneMonitor(episode["cam"], episode["base"], Scene().ik)
    mon.reset(fr[0][0], fr[0][1])
    rng = np.random.default_rng(3)
    m, _, _ = hand_mask(fr[1][0].shape, rng, "left", 0.4, 1.0)
    assert mon.update(0.2, composite(fr[1][0], m, TONES["medium"], rng), fr[1][1])["intrusion"]
    assert mon.state == "intrusion" and not mon.confirm(0.3)
    r = mon.update(0.4, fr[2][0], fr[2][1])                   # hand gone
    assert not r["intrusion"] and mon.state == "waiting_confirm"
    assert not mon.confirm(0.9)                               # < 1 s clear: refused
    mon.update(1.5, fr[3][0], fr[3][1])
    assert mon.confirm(1.5) and mon.state == "clear"


def test_guard_holds_mock_arm_on_intrusion():
    from zone_eval import TONES, composite, hand_mask
    from visor.hw.factory import make_mock_backend
    from visor.safety.guard import attach
    be = make_mock_backend(seed=4, cam_params="nominal", with_depth=False)
    g = attach(be, "trial", force=None, zone=True)
    rgb, _ = be.observe_camera()                              # first frame = background
    rng = np.random.default_rng(0)
    m, _, _ = hand_mask(rgb.shape, rng, "bottom", 0.45, 1.0)
    g.frame(be.time + 0.2, composite(rgb, m, TONES["dark"], rng), be.joints())
    assert be.safety.state == "hold" and g.counts["safety_hold"] == 1
    q = be.joints()
    be.step(q + np.r_[0.3, 0, 0, 0, 0, 0])
    assert np.allclose(be.ctrl, be.safety.hold_target)         # holding: the command is not executed
    g.frame(be.time + 0.4, rgb, be.joints())
    assert not g.confirm_zone(be.time + 0.6)
    g.frame(be.time + 1.6, rgb, be.joints())
    assert g.confirm_zone(be.time + 1.6) and be.safety.state == "ok"
    assert g.counts["safety_hold"] == 1
