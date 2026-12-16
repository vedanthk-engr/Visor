"""Upgrade E — split-conformal surprise thresholds per phase.

The surprise score is the runtime metric (max over cubes of the +8-step position error + 0.03 x held mismatch).
For each phase {reach, grasp, carry, place} the threshold is the split-conformal quantile
``ceil((n + 1)(1 - alpha)) / n`` of the calibration scores, which bounds the false-alarm rate on exchangeable
held-out data by ``alpha``. The phase is read from the current state, so it is identical offline and at runtime and
can be recalibrated on real logs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM

PHASES = ("reach", "grasp", "carry", "place")


def phase_of(S: np.ndarray) -> np.ndarray:
    """Phase index per state (N,) from held flags, gripper and bin positions."""
    S = np.atleast_2d(S)
    N = len(S)
    cubes = S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(N, 3, CUBE_DIM)
    bins = S[:, ROBOT_DIM + 21:STATE_DIM].reshape(N, 3, 2)
    g = S[:, 6:9]
    held = cubes[:, :, 3] > 0.5
    sorted_ = cubes[:, :, 4] > 0.5
    d_cube = np.linalg.norm(cubes[:, :, :2] - g[:, None, :2], axis=-1)
    d_bin = np.linalg.norm(bins - g[:, None, :2], axis=-1)
    ph = np.zeros(N, int)
    near_cube = ((d_cube < 0.04) & ~sorted_).any(1)
    ph[near_cube] = 1
    any_held = held.any(1)
    ph[any_held] = 2
    near_bin = (held & (d_bin < 0.06)).any(1)
    ph[any_held & near_bin] = 3
    return ph


def surprise_scores(pred8: np.ndarray, actual8: np.ndarray) -> np.ndarray:
    pc = pred8[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    ac = actual8[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    return np.max(np.linalg.norm(pc[:, :, :3] - ac[:, :, :3], axis=-1) + 0.03 * np.abs(pc[:, :, 3] - ac[:, :, 3]), 1)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def calibrate(scores: np.ndarray, phases: np.ndarray, alpha: float = 0.05, min_n: int = 50) -> dict:
    """Per-phase thresholds (phases with fewer than ``min_n`` samples use the pooled threshold)."""
    pooled = conformal_quantile(scores, alpha)
    thr = {}
    for k, name in enumerate(PHASES):
        s = scores[phases == k]
        thr[name] = conformal_quantile(s, alpha) if len(s) >= min_n else pooled
    return dict(alpha=alpha, pooled=pooled, thresholds=thr,
                n={name: int((phases == k).sum()) for k, name in enumerate(PHASES)})


class ConformalThresholds:
    def __init__(self, d: dict):
        self.d = d
        self.thr = np.array([d["thresholds"][p] for p in PHASES])

    @staticmethod
    def load(path: str | Path = "results/v3/conformal.json") -> "ConformalThresholds | None":
        p = Path(path)
        return ConformalThresholds(json.loads(p.read_text())["calibration"]) if p.exists() else None

    def threshold(self, s_now: np.ndarray) -> float:
        return float(self.thr[phase_of(s_now)[0]])
