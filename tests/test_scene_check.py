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
