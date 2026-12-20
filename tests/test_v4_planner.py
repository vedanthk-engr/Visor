"""v4 planner parts that need no simulation: calibrated collision chances, acceptance rule, wrist inputs, final test plan."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visor.planning.event_calibration import EventCalibration


def test_calibration_keeps_the_order_and_the_other_events():
    c = EventCalibration({"collision": dict(x=[0, 0.2, 1], y=[0, 0.6, 1])}, veto=0.3)
    e = np.tile([[0.1, 0.2, 0.0, 0.4]], (5, 1))
    e[:, 2] = [0, 0.05, 0.1, 0.3, 0.9]
    o = c(e)
    assert np.all(np.diff(o[:, 2]) > 0) and np.allclose(o[:, [0, 1, 3]], e[:, [0, 1, 3]])
    assert np.isclose(o[2, 2], 0.3) and np.isclose(e[2, 2], 0.1)          # the input is not changed


def test_acceptance_rule():
    from round_v4 import verdict
    old = dict(success=100, contact=50, time_s=20.0, cats=dict(rim=5, std14=14))
    new = lambda s, c, t, rim: dict(success=s, contact=c, time_s=t, cats=dict(rim=rim, std14=14))
    assert verdict(new(102, 90, 21, 5), old)[0]                           # more scenes
    assert not verdict(new(104, 10, 20, 3), old)[0]                       # more scenes, but one category lost two
    assert not verdict(new(99, 0, 10, 5), old)[0]                         # fewer scenes
    assert verdict(new(100, 40, 20.2, 4), old)[0]                         # as many, less contact
    assert not verdict(new(100, 40, 22, 5), old)[0]                       # as many, but slower


def test_final_test_scenes_do_not_overlap():
    from evaluate_v4 import jobs_v4
    J = jobs_v4("x")
    by = {}
    for j in J:
        by.setdefault(j["seed"], set()).add(j["suite"])
    assert all(len(v) == 1 for v in by.values())
    assert min(by) >= 995200 and not any(995000 <= s <= 995110 or 996000 <= s <= 996110 for s in by)
    k = [(j["suite"], j["seed"], j["variant"]) for j in J]
    assert len(set(k)) == len(k)
    assert sum(j["suite"] == "gen" and j["variant"] == "overhead_wrist" for j in J) == 25
