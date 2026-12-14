"""Upgrade C: stall detector."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.planning.stall import StallDetector  # noqa: E402


def test_repeat_without_progress_stalls_and_penalises():
    d = StallDetector(k_repeat=4, n_no_progress=50)
    fired = [d.update(0.0, ("grasp", 1, -1)) for _ in range(6)]
    assert any(fired) and d.n_stalls == 1
    c = [SimpleNamespace(kind="grasp", cube=1), SimpleNamespace(kind="reach", cube=1)]
    assert list(d.penalties(c)) == [d.penalty, 0.0]


def test_progress_prevents_stall():
    d = StallDetector(k_repeat=4, n_no_progress=4)
    assert not any(d.update(0.1 * k, ("carry", 0, 0)) for k in range(20))


def test_inactive_counts_but_does_not_penalise():
    d = StallDetector(active=False, n_no_progress=3)
    for _ in range(5):
        d.update(0.0, None)
    assert d.n_stalls >= 1 and not d.penalties([SimpleNamespace(kind="grasp", cube=0)]).any()
