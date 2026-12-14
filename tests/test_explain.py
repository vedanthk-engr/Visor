"""Upgrade I: explanations — chosen vs runner-up terms sum to the scores and the reason names the deciding term."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.planning.explain import explain  # noqa: E402
from visor.planning.scorer import score  # noqa: E402

W = dict(progress=1.0, grasp=0.5, place=0.5, collision=2.0, drop=1.0, uncertainty=0.5, commit=0.1)


def test_explain_terms_sum_and_reason():
    rng = np.random.default_rng(0)
    s_now = rng.normal(size=36) * 0.05
    pred = dict(state16=s_now[None] + rng.normal(size=(4, 36)) * 0.02, events=rng.uniform(size=(4, 4)),
                uncertainty=rng.uniform(0, 0.01, 4))
    sc = score(s_now, pred, W, np.ones(3, bool), True, commit=np.array([1, 0, 0, 0.0]))
    cands = [SimpleNamespace(id=10 + k, kind="pick", cube=k % 3, bin=-1) for k in range(4)]
    best = int(np.argmax(sc["score"]))
    e = explain(cands, sc, cands[best].id, W)
    assert abs(sum(e["chosen_terms"].values()) - sc["score"][best]) < 1e-3
    assert e["margin"] >= 0 and e["runner_up"] != cands[best].id
    assert "over" in e["reason"] and "mostly" in e["reason"]


def test_explain_without_scores():
    c = SimpleNamespace(id=1, kind="look", cube=-1, bin=-1, describe=lambda: "look")
    assert explain([c], None, 1, mode="scripted")["reason"] == "scripted: look"
