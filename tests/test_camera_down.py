"""Real gripper with the wrist camera hanging down: scenes keep clear of the base, RealSafety refuses, sim unchanged."""
import math

import numpy as np
import pytest

from visor.hw.camera_guard import MIN_BIN_REACH, MIN_CUBE_REACH, MIN_MM, CameraClearance, camera_down, reach_ok, sample_real
from visor.robot_spec import SPEC


@pytest.fixture(scope="module")
def clear():
    return CameraClearance()


@pytest.fixture(scope="module")
def ik():
    from visor.control.ik import IKSolver
    return IKSolver()


def grasp(ik, r, z=0.015):
    p = np.array([0.0, -r, z])
    return np.r_[ik.solve_robust(p, ik.natural_yaw(p[:2]), None)[0], 0.5]


def test_close_grasp_is_blocked_and_the_allowed_ring_is_clear(clear, ik):
    assert clear.mm(grasp(ik, 0.12)) < MIN_MM
    assert clear.mm(SPEC.park_q) > 30
    for r in np.arange(MIN_CUBE_REACH, 0.226, 0.01):
        assert clear.mm(grasp(ik, r)) > 2 * MIN_MM
    for r in (MIN_BIN_REACH, 0.18, 0.22):
        assert clear.mm(grasp(ik, r, 0.08)) > MIN_MM


def test_may_always_move_away(clear, ik):
    near, far = grasp(ik, 0.12), grasp(ik, 0.17)
    assert clear.refuses(far, near)
    assert not clear.refuses(near, far)


@pytest.mark.parametrize("cond", ["standard", "layout", "combined"])
def test_real_scenes(cond):
    for s in range(1400000, 1400008):
        c = sample_real(s, cond)
        assert reach_ok(c) and c.to_dict() == sample_real(s, cond).to_dict()
        assert min(math.dist(p, c.base[:2]) for p in c.cube_xy) >= MIN_CUBE_REACH


def test_only_the_real_arm():
    assert camera_down({"wrist_camera_side": "opposite"})
    assert not camera_down({"wrist_camera_side": "opposite"}, real=False) and not camera_down({})
    from visor.sim.randomize import sample_scene
    assert sample_scene(1300000, "standard").config_id() == "2d62350760"      # the trained scenes have not changed


def test_judge_scenes_fit_the_picture():
    from visor.finale.runner import trials_for
    from visor.finale.scenegen import Geometry, generate_all
    trials = trials_for("ps_official", 1400000, dict(n_standard=5, n_changed=5, n_ablation=0, n_mixed=0, n_norecal=0))
    for s in generate_all(trials, Geometry.nominal(), camera_down=True):
        assert s.checks["ok"] and reach_ok(s.scene_config())
