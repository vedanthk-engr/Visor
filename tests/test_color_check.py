"""The colour step on the real table: the desk's own colours do not count, red is averaged across the hue wrap, and the
detector that the arm uses must see every cube and bin."""
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from visor.hw import calibrate as C
from visor.robot_spec import SPEC


class Camera:
    def __init__(self, *pics):
        self.pics, self.k = pics, 0

    def read(self):
        return SimpleNamespace(rgb=self.pics[self.k])


class Operator:
    def __init__(self, cam):
        self.cam = cam

    def show_empty(self):
        self.cam.k = 0
        return True

    def show_color(self, name):
        self.cam.k = 1


def desk():
    """Wood with a dark green-black hole and a bright bluish sheet: all "coloured", none of it a cube."""
    im = np.full((540, 960, 3), (106, 80, 60), np.uint8)
    im[20:90, 680:760] = (4, 12, 6)
    im[340:, 50:350] = (150, 190, 252)
    return im


def test_empty_table_is_refused():
    cam = Camera(desk(), desk())
    r = C.cal_colors(cam, Operator(cam))
    assert not r["ok"] and all(v == 0 for v in r["residuals"].values())


def test_cubes_measured_and_red_wraps():
    im = desk()
    im[200:235, 400:417] = cv2.cvtColor(np.uint8([[[177, 210, 200]]]), cv2.COLOR_HSV2RGB)[0, 0]
    im[200:235, 417:434] = cv2.cvtColor(np.uint8([[[3, 210, 200]]]), cv2.COLOR_HSV2RGB)[0, 0]
    im[200:235, 500:535] = (30, 150, 60)
    im[200:235, 600:635] = (30, 70, 190)
    cam = Camera(desk(), im)
    r = C.cal_colors(cam, Operator(cam))
    assert r["ok"], r
    red = r["colors"]["red"]
    assert min(red["hue_mean"], 180 - red["hue_mean"]) < 3 and red["hue_std"] < 5, red


def test_detector_sees_all_objects():
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene
    sc = Scene()
    cfg = sample_scene(3, "standard")
    sc.reset(cfg)
    sc.d.qpos[:6] = SPEC.park_q                            # folded back, as on the real table
    mujoco.mj_forward(sc.m, sc.d)
    rgb = sc.observe_camera()[0]
    q = sc.d.qpos[:6].copy()
    found, img = C.see_objects(Camera(rgb), sc.camera_params(), cfg.base, q)
    assert img.shape == rgb.shape
    for i, n in enumerate(("red", "green", "blue")):
        assert found[f"{n} cube"] and np.linalg.norm(np.array(found[f"{n} cube"]) - cfg.cube_xy[i]) < 0.006, found
        assert found[f"{n} bin"] and np.linalg.norm(np.array(found[f"{n} bin"]) - cfg.bin_xy[i]) < 0.008, found


def test_wood_reference_and_turned_bins():
    """Real-table mode: brown wood under coloured, uneven light, one bin turned by 7 degrees, all bins 91 mm wide."""
    import math

    from visor.perception.rgb_estimator import RGBEstimator
    from visor.sim.scene import Scene
    sc = Scene()
    cam = dict(sc.camera_params(), surface=dict(margin=[0.04, 0.035, 0.155], bin_half=0.0455))
    est = RGBEstimator(cam, (0.0, 0.22, 0.0))
    im = np.full((cam["h"], cam["w"], 3), (150, 105, 80), np.float32)
    paint = [(200, 60, 45), (45, 130, 60), (40, 80, 190)]

    def box(c, yaw, half, h, col, floor=None):
        cs, sn = math.cos(yaw), math.sin(yaw)
        q = lambda e, z: est.project(np.array([[c[0] + cs * a - sn * b, c[1] + sn * a + cs * b, z]  # noqa: E731
                                               for a, b in ((e, e), (e, -e), (-e, -e), (-e, e))]))
        cv2.fillConvexPoly(im, cv2.convexHull(np.r_[q(half, 0), q(half, h)].astype(np.float32)).astype(np.int32), col)
        if floor:
            cv2.fillConvexPoly(im, q(half - 0.004, h).astype(np.int32), floor)

    bins, yaws = np.array([[0.17, 0.0], [0.0, -0.06], [-0.17, 0.0]]), np.radians([0, -3, 7])
    cubes = np.array([[0.09, 0.08], [-0.01, 0.07], [-0.10, 0.08]])
    for i in range(3):
        box(bins[i], yaws[i], 0.0455, 0.030, paint[i], (75, 75, 72))
        box(cubes[i], 0.2, 0.0125, 0.025, paint[i])
    x = np.linspace(0, 1, cam["w"])[None, :, None]
    im = np.clip(im * ((1 - x) * np.array([0.75, 1.0, 1.25]) + x * np.array([1.0, 1.0, 1.0])), 0, 255).astype(np.uint8)
    assert est.detect_bins(im) is not None
    assert np.abs(est.bins_world - bins).max() < 0.004, est.bins_world
    assert np.degrees(np.abs(est.bin_yaw - yaws)).max() < 1.5, est.bin_yaw
    p, _, seen = est.detect_cubes(im)
    assert seen.all() and np.abs(p[:, :2] - cubes).max() < 0.004, p


def test_sagging_camera_is_followed(tmp_path):
    """The camera head turns by half a degree: the table map is corrected; a camera that somebody moved is measured again,
    and refused when it shows too little of the same table (never a guess)."""
    import yaml

    from visor.hw import wood
    K = np.array([[1060.0, 0, 480], [0, 1060.0, 270], [0, 0, 1]])
    R0, pos = np.diag([-1.0, -1.0, 1.0]), np.array([0.0, 0.0, 0.8])
    (tmp_path / "camera.yaml").write_text(yaml.safe_dump(dict(K=K.tolist(), dist=[0.0] * 5, w=960, h=540)))
    (tmp_path / "table.yaml").write_text(yaml.safe_dump(dict(R=R0.tolist(), pos=pos.tolist())))
    rng = np.random.default_rng(0)
    grain = sum(cv2.GaussianBlur(rng.normal(0, 1, (900, 1300)).astype(np.float32), (0, 0), sigmaX=6 * s, sigmaY=s) * s * 2
                for s in (1.0, 2.0, 4.0))
    wood_im = np.clip(np.dstack([150 + 14 * grain, 110 + 11 * grain, 80 + 8 * grain]), 0, 255).astype(np.uint8)

    def picture(R):
        H = K @ (C.CV_TO_MJ @ R.T) @ (C.CV_TO_MJ @ R0.T).T @ np.linalg.inv(K) @ np.array([[1, 0, -170], [0, 1, -180], [0, 0, 1.0]])
        return cv2.warpPerspective(wood_im, H, (960, 540))

    cam = C.cam_dict(K, 960, 540, R0, pos, [0.0] * 5)
    wood.save_reference(tmp_path, picture(R0))
    turned = cv2.Rodrigues(np.radians([0.5, 0.1, 0.0]))[0] @ R0
    new, mm, why = wood.follow(tmp_path, cam, picture(turned))
    assert not why and 5 < mm < 12
    P = np.array([[x, y, 0.0] for x in (-0.2, 0.2) for y in (-0.1, 0.1)])
    assert np.abs(C.project(new, P) - C.project(dict(cam, R=turned), P)).max() < 0.7
    moved = cv2.Rodrigues(np.radians([5.0, 0.0, 0.0]))[0] @ R0
    new, mm, why = wood.follow(tmp_path, cam, picture(moved))
    assert not why and mm > 40
    assert np.abs(C.project(new, P) - C.project(dict(cam, R=moved), P)).max() < 1.5
    assert wood.follow(tmp_path, cam, picture(cv2.Rodrigues(np.radians([20.0, 0.0, 0.0]))[0] @ R0))[0] is None
