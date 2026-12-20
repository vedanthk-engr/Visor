"""v3 compiled kernels must reproduce the v2 numpy / MuJoCo implementations."""
import math

import numpy as np
import pytest

from visor.control.ik import IKSolver
from visor.perception.state_estimator import StateEstimator, chroma_masks


@pytest.fixture(scope="module")
def iks():
    a, b = IKSolver(), IKSolver()
    b.compiled = False
    return a, b


def test_fk_matches_mujoco(iks):
    new, old = iks
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(new.lo, new.hi)
        (p1, R1), (p2, R2) = new.fk(q), old.fk(q)
        assert np.allclose(p1, p2, atol=1e-10) and np.allclose(R1, R2, atol=1e-10)


def test_ik_matches_v2(iks):
    new, old = iks
    rng = np.random.default_rng(1)
    for _ in range(150):
        r, phi = rng.uniform(0.1, 0.3), rng.uniform(-1.4, 1.4)
        pos = np.array([r * math.sin(phi), -r * math.cos(phi), rng.uniform(0.01, 0.12)])
        yaw = rng.uniform(-1.5, 1.5)
        for w in (0.15, 0.02):
            (q1, e1), (q2, e2) = new.solve(pos, yaw, rot_weight=w), old.solve(pos, yaw, rot_weight=w)
            assert np.allclose(q1, q2, atol=1e-6) and abs(e1 - e2) < 1e-6


def test_clear_yaw_matches_v2(iks):
    new, old = iks
    rng = np.random.default_rng(2)
    for _ in range(200):
        b, o, p = rng.uniform(-0.2, 0.2, (3, 2)), rng.uniform(-0.2, 0.2, (2, 2)), rng.uniform(-0.2, 0.2, 2)
        y = rng.uniform(-0.8, 0.8)
        assert abs(new.clear_yaw(p, y, b, o) - old.clear_yaw(p, y, b, o)) < 1e-12


def test_front_end_matches_v2_masks():
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    sc = Scene()
    sc.want_depth = True
    for seed, cond in ((850000, "standard"), (851200, "combined"), (850600, "lighting")):
        sc.reset(sample_scene(seed, cond, make_reach_check(sc)))
        rgb, depth = sc.observe_camera()
        est = StateEstimator(sc.camera_params())
        est.detect_bins(rgb, depth)
        P, lab, wall = est.front(rgb, depth, est.bins_world)
        P0, m0 = est.backproject(depth), chroma_masks(rgb)
        assert np.allclose(P, P0, atol=1e-9)
        for k, c in enumerate(("red", "green", "blue", "magenta")):
            assert ((((lab >> k) & 1) > 0) != m0[c]).mean() < 1e-5
        assert np.array_equal(wall.astype(bool), est._bin_wall_mask(P0) & (lab > 0))


@pytest.mark.parametrize("ck", ["checkpoints/frozen/v2/visor_wm.pt", "checkpoints/frozen/v2/flat_mlp.pt"])
@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_fused_ensemble_matches_members(ck, backend):
    from visor.models.ensemble import WorldModelEnsemble
    from visor.models.fused import FusedEnsemble
    ens = WorldModelEnsemble.load(ck)
    fus = FusedEnsemble(ens, backend)
    assert fus.backend == backend
    rng = np.random.default_rng(0)
    S = ens.norm.stats["s_mean"] + rng.normal(size=(48, 36)) * ens.norm.stats["s_std"]
    A = ens.norm.stats["a_mean"] + rng.normal(size=(48, 16, 6)) * ens.norm.stats["a_std"]
    a, b = ens.predict(S, A), fus.predict(S, A)
    for k in ("state8", "state16", "events", "uncertainty"):
        assert np.abs(a[k] - b[k]).max() < 1e-4, k
