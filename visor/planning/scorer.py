"""Score candidates on the world model's PREDICTED outcome.

score = w_prog * Δprogress + w_g * P(grasp) + w_p * P(place) - w_c * P(collision) - w_d * P(drop) - w_u * uncertainty

progress(s) = Σ_i [ SORT * c_i  -  DIST * (1 - c_i) * ||cube_i - matching_bin_i||_xy  +  HOLD * h_i * (1 - c_i) ]
              - REACH * (1 - max_i h_i) * min_{i unsorted} ||gripper - cube_i||
with c_i = P(cube i in its matching bin) x [predicted cube xy lies inside that bin], h_i = P(cube i held)
(probabilities through a 0.3-0.8 confidence dead-zone). The geometric gate uses the model's own predicted position:
the in-bin flag alone was over-confident for wrong-bin placements, which never occur in the expert data. Sorting order is therefore NOT fixed:
it emerges from whichever predicted outcome increases progress the most.
"""
from __future__ import annotations

import numpy as np

from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM

SORT, DIST, HOLD, REACH = 2.0, 3.0, 0.5, 3.0
BIN_GATE = (0.035, 0.055)  # predicted distance to the matching bin centre (m): inside -> 1, outside -> 0 (inner half-width 0.04)


def confident(p: np.ndarray) -> np.ndarray:
    """Dead-zone on predicted flag probabilities: p < 0.3 counts as 0, p > 0.8 as 1.

    Prevents small hallucinated probabilities (x large bonuses) from outweighing real geometric progress.
    """
    return np.clip((p - 0.3) / 0.5, 0.0, 1.0)


def progress(S: np.ndarray, unsorted_now: np.ndarray) -> np.ndarray:
    """S (N,36) states (flags may be probabilities). ``unsorted_now`` (3,) bool from the current observation."""
    S = np.atleast_2d(S)
    N = len(S)
    cubes = S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(N, 3, CUBE_DIM)
    bins = S[:, ROBOT_DIM + 21:STATE_DIM].reshape(N, 3, 2)
    g = S[:, 6:9]
    pos, h, c = cubes[:, :, :3], confident(cubes[:, :, 3]), confident(cubes[:, :, 4])
    D = np.linalg.norm(pos[:, :, :2] - bins, axis=-1)
    c = c * np.clip((BIN_GATE[1] - D) / (BIN_GATE[1] - BIN_GATE[0]), 0.0, 1.0)
    p = (SORT * c - DIST * (1 - c) * D + HOLD * h * (1 - c)).sum(1)
    if unsorted_now.any():
        dg = np.linalg.norm(pos - g[:, None], axis=-1)[:, unsorted_now].min(1)
        p -= REACH * (1 - h.max(1)) * dg
    return p


def score(s_now: np.ndarray, pred: dict, weights: dict, unsorted_now: np.ndarray, use_uncertainty: bool = True,
          commit: np.ndarray | None = None) -> dict:
    p0 = progress(s_now[None], unsorted_now)[0]
    p1 = progress(pred["state16"], unsorted_now)
    ev = pred["events"]
    dprog = p1 - p0
    unc = pred["uncertainty"] if use_uncertainty else np.zeros(len(p1))
    total = (weights["progress"] * dprog + weights["grasp"] * ev[:, 0] + weights["place"] * ev[:, 1]
             - weights["collision"] * ev[:, 2] - weights["drop"] * ev[:, 3] - weights["uncertainty"] * unc)
    terms = dict(progress=weights["progress"] * dprog, grasp=weights["grasp"] * ev[:, 0],
                 place=weights["place"] * ev[:, 1], collision=-weights["collision"] * ev[:, 2],
                 drop=-weights["drop"] * ev[:, 3], uncertainty=-weights["uncertainty"] * unc)
    if commit is not None:  # small switching cost: keep pursuing the previously chosen cube/bin (anti-thrashing)
        total = total + weights.get("commit", 0.0) * commit
        terms["commit"] = weights.get("commit", 0.0) * np.asarray(commit, float)
    return dict(score=total, dprogress=dprog, p_grasp=ev[:, 0], p_place=ev[:, 1], p_collision=ev[:, 2],
                p_drop=ev[:, 3], uncertainty=pred["uncertainty"], terms=terms)
