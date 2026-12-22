"""v5 Twin Divergence Monitor: the lock-step twin agrees with an undisturbed world, and reports an arm that is not where
its commands put it and a cube that was moved (pure simulation; nothing hardware-facing)."""
from __future__ import annotations

import numpy as np

from visor.data.expert import gt_observation
from visor.hw.twin import TwinShadow
from visor.sim.randomize import sample_scene
from visor.sim.scene import Scene


def _world():
    w = Scene()
    w.reset(sample_scene(1050700, "standard"))
    return w


def test_twin_follows_an_undisturbed_world():
    w, tw = _world(), TwinShadow()
    assert tw.check(w.joints(), gt_observation(w)) is None            # first call only seeds
    q = w.joints().copy()
    for k in range(8):                                                 # the same commands to world and twin
        cmd = q + np.array([0.02 * k, -0.01 * k, 0.01 * k, 0, 0, 0])
        w.step(cmd)
        tw.step(cmd)
    d = tw.check(w.joints(), gt_observation(w))
    assert d["steps"] == 8
    assert d["link_max_mm"] < 3.0, d
    assert d["cube_max_mm"] < 3.0, d


def test_twin_reports_a_blocked_arm_and_a_moved_cube():
    w, tw = _world(), TwinShadow()
    tw.check(w.joints(), gt_observation(w))
    q = w.joints().copy()
    cmd = q + np.array([0.25, 0, 0, 0, 0, 0])                          # the twin turns the shoulder; the "arm" stays put
    for _ in range(8):
        tw.step(cmd)
        w.step(q)
    obs = gt_observation(w)
    obs.cube_pos[1][:2] += [0.05, 0.0]                                 # someone pushed the green cube 5 cm
    d = tw.check(w.joints(), obs)
    assert d["link_max_mm"] > 20.0, d
    assert 45.0 < d["cube_mm"][1] < 55.0, d
    assert d["cube_mm"][0] < 3.0 and d["cube_mm"][2] < 3.0, d
    s = tw.summary()
    assert s["n"] == 1 and s["cube_max_mm"] == d["cube_max_mm"]
