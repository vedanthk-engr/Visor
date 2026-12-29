"""Real arm, objects anywhere: moved camera, intrusion protocol, planner speed under the demo profile."""
import cv2
import numpy as np

from visor.safety.zone import CameraWatch


def _wood(seed=0):
    rng = np.random.default_rng(seed)
    g = sum(cv2.GaussianBlur(rng.normal(0, 1, (700, 1200)).astype(np.float32), (0, 0), sigmaX=6 * s, sigmaY=s) * s * 2 for s in (1.0, 2.0, 4.0))
    return np.clip(np.dstack([150 + 14 * g, 110 + 11 * g, 80 + 8 * g]), 0, 255).astype(np.uint8)


def test_camera_watch_tells_a_moved_camera_from_a_hand():
    big = _wood()
    view = lambda dx, dy: big[80 + dy:620 + dy, 120 + dx:1080 + dx].copy()
    w = CameraWatch()
    w.reset(view(0, 0))
    hand = view(0, 0)
    cv2.ellipse(hand, (700, 400), (260, 90), 30, 0, 360, (190, 140, 120), -1)
    assert not any(w.update(p) for p in [view(0, 0)] * 4 + [view(1, 1)] * 4 + [hand] * 4)
    assert [w.update(view(12, 7)) for _ in range(3)] == [False, False, True]      # only after three pictures in a row
    assert not w.update(view(0, 0))


def test_nothing_moves_until_the_moved_camera_is_measured():
    """C during a hold: refused while the picture moves or ``relocate`` gives a reason, accepted when it succeeds."""
    from visor.hw.factory import make_mock_backend
    from visor.safety.guard import attach
    be = make_mock_backend(seed=4, cam_params="nominal", with_depth=False)
    g = attach(be, "trial", force=None, zone=True)
    be.observe_camera()
    g.holding.add("zone")
    g.zone.state = "intrusion"
    be.safety.enter_hold()
    answers = ["camera position unclear", ""]
    g.relocate = lambda: answers.pop(0)
    t = be.time
    assert not g.confirm_zone(t) and len(answers) == 2                             # not still yet: not even tried
    g.zone.still_since = t - 5
    assert not g.confirm_zone(t) and be.safety.state == "hold"
    q = be.joints()
    be.step(q + np.r_[0.3, 0, 0, 0, 0, 0])
    assert np.allclose(be.ctrl, be.safety.hold_target)
    assert g.confirm_zone(t) and be.safety.state == "ok" and not g.holding


def test_planner_knows_the_speed_of_the_demo_profile():
    """The demo profile is slower than the planner's moves: they are stretched, or the jaw opens before the arm arrives."""
    from visor.hw.factory import make_mock_backend
    from visor.safety.profiles import apply
    be = make_mock_backend(seed=4, cam_params="nominal", with_depth=False, slow=True)
    for name in ("trial", "demo"):
        apply(be.safety, name)
        assert 1.4 * 0.9 * be.safety.speed_scale <= be.safety.cfg.max_speed * be.safety.cfg.slow_factor + 1e-9


def test_only_the_cropped_part_counts():
    from visor.hw.scene_check import crop
    from visor.safety.zone import ZoneMonitor
    from visor.sim.scene import Scene
    sc = Scene()
    cubes, bins = np.array([[0.1, 0.09], [-0.1, 0.055], [0.12, 0.03]]), np.array([[-0.19, 0.13], [0.18, 0.12], [0.0, 0.02]])
    few = np.array(crop(np.full((3, 2), np.nan), np.full((3, 2), np.nan), (0, 0.22)))     # nothing found yet: the whole work area
    assert np.ptp(few, axis=0).min() > 0.35
    cam = dict(sc.camera_params(w=960, h=540), roi=crop(cubes, bins, (0.0, 0.22)))
    z = ZoneMonitor(cam, ik=sc.ik)
    m = z.est.roi_mask(540, 960)
    assert 0.1 < m.mean() < 0.95
    table = np.full((540, 960, 3), (238, 236, 230), np.uint8)
    z.reset(table, None)
    outside, inside = table.copy(), table.copy()
    outside[~m] = (150, 100, 80)
    ys, xs = np.nonzero(m)
    k = int(np.argmin(xs))
    cv2.circle(inside, (int(xs[k]) + 60, int(ys[k])), 60, (150, 100, 80), -1)       # reaches in across the crop's edge
    assert not z.update(0.1, outside, None)["intrusion"]
    assert z.update(0.2, inside, None)["intrusion"]


def test_the_empty_table_has_no_arm_and_no_shadow_in_it():
    """The calibration picture shows the upright arm, its shadow and a cable: none of that is "the bare table"."""
    from visor.hw.scene_check import plain
    wood = _wood()[80:215, 120:360].copy()
    img = wood.copy()
    img[90:135, 90:125] = (235, 240, 245)                                     # arm
    img[80:135, 125:160] = (img[80:135, 125:160] * 0.3).astype(np.uint8)       # its shadow
    skip = np.zeros(img.shape[:2], bool)
    skip[88:, 88:127] = True
    p = plain(img, skip).astype(float)
    assert np.abs(np.log(p[85:, 90:158] / wood[85:, 90:158].mean((0, 1)))).max() < 0.15


def test_lamp_off_and_another_lamp():
    from types import SimpleNamespace
    from visor.app.station import Station
    st = SimpleNamespace(trial=None, req=None, job=None, _light_t=None, _lit_t=0.0)
    f = lambda v: Station._other_light(st, dict(light=v))
    assert not f(1.0) and not f(None) and not f(0.5) and st._light_t is not None          # not at once: a hand passing by
    st._light_t -= 4
    assert f(0.5) and not f(0.5)                                                           # once, not over and over
    st._light_t, st._lit_t, st.trial = 1.0, 0.0, dict(condition="lighting")
    assert not f(0.5)                                                                      # a trial keeps its light


def test_a_cube_in_the_gripper_is_no_surprise_when_only_the_timing_differs():
    from types import SimpleNamespace
    from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM
    from visor.planning.mpc import VisorAgent
    cubes = np.array([[0.1, -0.2, 0.05], [-0.1, -0.2, 0.0125], [0.0, -0.25, 0.0125]])
    held = np.array([True, False, False])
    obs = SimpleNamespace(joints=np.zeros(6), cube_pos=cubes, held=held, in_bin=np.zeros((3, 3), bool), bin_xy=np.zeros((3, 2)))
    g = np.array([0.1, -0.2, 0.058])
    pred = np.zeros(STATE_DIM, np.float32)
    pred[6:9] = g - [0.01, 0, 0.03]                                            # the model expects the gripper lower
    c = pred[ROBOT_DIM:ROBOT_DIM + 21].reshape(3, CUBE_DIM)
    c[:, :3], c[0, 3] = cubes, 1.0
    c[0, :3] -= [0.01, 0, 0.03]
    ask = lambda real: VisorAgent.surprise_metric(SimpleNamespace(any_speed=real), pred, obs, g)
    assert ask(False) > 0.03 and ask(True) < 0.002                              # simulation: unchanged
    c[0, :3] += [0.03, 0, 0]                                                   # it sits elsewhere in the gripper: slipped
    assert ask(True) > 0.02
    c[0, :3] -= [0.03, 0, 0]
    obs.held = np.zeros(3, bool)                                               # dropped
    assert ask(True) > 0.03
