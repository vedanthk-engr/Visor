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


def test_own_shadow_moving_away_is_no_intrusion():
    """The parked arm's shadow is learnt into the background; when the arm swings away the table gets bright again."""
    from zone_eval import TONES, composite, hand_mask
    from visor.safety.zone import ZoneConfig, ZoneMonitor
    from visor.sim.scene import Scene
    sc = Scene()
    cam = sc.camera_params(w=960, h=540)
    table = np.full((540, 960, 3), (238, 236, 230), np.uint8)
    parked = table.copy()
    parked[0:180, 100:330] = (table[0:180, 100:330] * 0.45).astype(np.uint8)      # shadow, touching the picture edge
    old = ZoneMonitor(cam, ik=sc.ik, cfg=ZoneConfig(uncover=False))
    new = ZoneMonitor(cam, ik=sc.ik)
    for m in (old, new):
        m.reset(parked, None)
    assert old.update(0.2, table, None)["intrusion"]           # the bug this test guards against
    assert not new.update(0.2, table, None)["intrusion"]
    rng = np.random.default_rng(5)
    for tone in ("light", "medium", "dark", "glove_blue"):     # a hand over that same patch is still seen
        m, _, _ = hand_mask(table.shape, rng, "top", 0.3, 1.0)
        assert new.update(0.4, composite(table, m, TONES[tone], rng), None)["intrusion"], tone


def test_agent_tells_the_zone_the_calibrated_base_and_waits_during_a_hold():
    from visor.control.primitives import PARK_Q
    from visor.hw.factory import make_mock_backend
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.safety.guard import attach
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check
    be = make_mock_backend(seed=4, cam_params="calibrate", with_depth=False)
    g = attach(be, "trial", force=None, zone=True)
    cfg = load_config()
    cfg["camera_mode"] = "overhead_only"
    ag = VisorAgent(be, cfg, None, mode="scripted", seed=1)
    scfg = sample_scene(1300070, "base_relocation", make_reach_check(be.world.scene))
    cal = ag.reset(scfg)
    assert cal["ok"] and g.zone.base_known and g.counts["safety_hold"] == 0
    assert np.hypot(*(np.asarray(g.zone.est.base[:2]) - scfg.base[:2])) < 0.01
    # a hold: the agent waits, sends no new targets, and goes on only after the operator's confirmation
    g.holding.add("zone")
    g.zone.state, g.zone.free_since = "waiting_confirm", be.time
    be.safety.enter_hold()
    q0, t0 = be.joints(), be.time

    def operator(_):
        if be.time - t0 > 2.0:
            g.confirm_zone(be.time)
    ag.on_control_step = operator
    assert ag._wait_hold() and not g.holding and be.safety.state == "ok"
    assert be.time - t0 >= 2.0 and np.abs(be.joints() - q0)[:5].max() < 0.03
    assert [e["kind"] for e in ag.events][-2:] == ["safety_wait", "safety_resume"]
    assert not ag._wait_hold()
