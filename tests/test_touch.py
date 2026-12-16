"""Upgrade A: proprioceptive touch classifier and its veto on the held inference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.perception.touch import TouchSensor, features  # noqa: E402

CKPT = Path("checkpoints/v2/touch.pt")


def test_features_shape():
    f = features(np.zeros(5), -np.ones(5), np.zeros(5), np.zeros(5), np.zeros(5))
    assert f.shape == (5, 6) and np.allclose(f[:, 2], -1)


@pytest.mark.skipif(not CKPT.exists(), reason="touch checkpoint not trained")
def test_touch_validation_metrics():
    import torch
    ev = torch.load(CKPT, map_location="cpu", weights_only=False)["eval"]["val"]
    assert ev["accuracy"] > 0.9
    assert ev["recall"]["cube"] > 0.9
    assert ev["wall_read_as_cube"] / max(1, ev["wall_total"]) < 0.1


@pytest.mark.skipif(not CKPT.exists(), reason="touch checkpoint not trained")
def test_touch_probs_normalised():
    s = TouchSensor.load(CKPT)
    p = s.probs(0.13, -0.15, 0.0, -0.5, 0.05)
    assert p.shape == (4,) and abs(p.sum() - 1) < 1e-5
