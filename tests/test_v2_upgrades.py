"""Upgrades E, K, the disturbance suite set-ups and the real-run unlock bookkeeping."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.planning.conformal import PHASES, calibrate, conformal_quantile, phase_of  # noqa: E402


def test_conformal_quantile_coverage():
    rng = np.random.default_rng(0)
    cal, test = rng.exponential(size=2000), rng.exponential(size=20000)
    q = conformal_quantile(cal, 0.05)
    assert 0.035 < (test > q).mean() < 0.065


def test_conformal_per_phase_and_small_phase_fallback():
    rng = np.random.default_rng(1)
    ph = np.r_[np.zeros(500, int), np.ones(500, int), np.full(10, 2)]
    sc = np.r_[rng.normal(1, 0.1, 500), rng.normal(5, 0.1, 500), rng.normal(9, 0.1, 10)]
    c = calibrate(sc, ph, 0.05, min_n=50)
    assert c["thresholds"]["reach"] < 1.3 < 4.5 < c["thresholds"]["grasp"]
    assert c["thresholds"]["carry"] == c["pooled"]


def test_phase_of_held_and_place():
    S = np.zeros((2, 36))
    S[:, 9 + 3] = 1.0                      # cube 0 held
    S[0, 6:8] = [0.3, 0.3]                 # gripper far from bin 0 (bin 0 at origin) -> carry
    assert [PHASES[k] for k in phase_of(S)] == ["carry", "place"]


def test_unlock_needs_three_consecutive_clean(tmp_path):
    from scripts.run_real import record_slow_episode
    ok = dict(success=True, cubes_correct=3)
    for _ in range(2):
        u = record_slow_episode(tmp_path, ok, {})
    assert not u["unlocked"]
    u = record_slow_episode(tmp_path, ok, {"estop": 1})     # a dirty episode resets the count
    assert u["clean_slow_episodes"] == 0
    for _ in range(3):
        u = record_slow_episode(tmp_path, ok, {"clamp_speed": 40})   # info-level clamps are fine
    assert u["unlocked"]


def test_residual_learns_constant_offset():
    import torch
    from visor.models.residual import train_residual

    class Base:
        kind, checkpoint_id, members = "dummy", "x", []

        def predict(self, S, A, members=None):
            return dict(state8=np.asarray(S, np.float32).copy(), state16=np.asarray(S, np.float32).copy())
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    def W(n):
        S = rng.normal(0, 0.05, (n, 36)).astype(np.float32)
        Y = S.copy()
        Y[:, 9:12] += 0.01                   # hardware moves cube 0 by +1 cm in x/y/z relative to the sim model
        return dict(S=S, A=rng.normal(0, 0.1, (n, 16, 6)).astype(np.float32), S8=Y, S16=Y)
    rw = train_residual(Base(), W(600), W(200), epochs=80)
    assert rw.info["val_mse"] < 0.2 * rw.info["val_mse_zero"]


def test_initial_state_disturbances():
    from visor.sim.disturb import Disturber
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    sc = Scene()
    for kind in ("wrong_bin", "cubes_touching", "cube_on_rim"):
        cfg = sample_scene(960000, "standard", make_reach_check(sc))
        sc.reset(cfg)
        d = Disturber(kind, 960000)
        d.on_reset(sc)
        assert d.info["applied"], kind
        if kind == "wrong_bin":
            assert sc.in_bin()[d.info["cube"], d.info["bin"]]
        if kind == "cubes_touching":
            i, k = d.info["cubes"]
            assert np.linalg.norm(sc.cube_pos()[i, :2] - sc.cube_pos()[k, :2]) < 0.032
    sc.close()
