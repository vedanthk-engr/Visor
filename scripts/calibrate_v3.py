"""Per-phase conformal surprise thresholds for the default model from held-out branching data (perceived states).

    python scripts/calibrate_v3.py --dirs data/v3/branch_r0      # -> results/v3/conformal.json, surprise_threshold.json

Uses executed (not counterfactual) windows of the validation split only. Calibration and check halves are split by
episode group. The check half also gets injected disturbances (one cube moved 2-6 cm) to measure detection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.dataset import CUBE_DIM, ROBOT_DIM  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402
from visor.planning.conformal import PHASES, calibrate, phase_of, surprise_scores  # noqa: E402
from visor.train.train_v3 import load_branch, predict_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", default=["data/v3/branch_r0"])
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    cfg = load_config()
    P = paths(cfg)
    alpha = float(cfg["upgrades"].get("conformal_alpha", 0.05))
    ens = WorldModelEnsemble.load(a.ckpt or str(P["checkpoints"] / "default.pt"))
    D = load_branch(a.dirs, ("val",))["val"]
    on_plan = D["src"] == 0                              # branch 0 = the chunk that was really executed
    D = {k: v[on_plan] for k, v in D.items()}
    pred = predict_all(ens, D["X"], D["A"])["state8"]
    rng = np.random.default_rng(0)
    act = D["Y8"].copy()
    act[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3] += rng.normal(0, 0.0015, (len(act), 3, 3))
    s, ph = surprise_scores(pred, act), phase_of(D["X"][:, :pred.shape[1]])
    blocks = np.array_split(np.arange(len(s)), 20)       # consecutive windows belong to the same episodes
    ci, hi = np.concatenate(blocks[0::2]), np.concatenate(blocks[1::2])
    cal = calibrate(s[ci], ph[ci], alpha)
    thr = np.array([cal["thresholds"][p] for p in PHASES])[ph[hi]]
    moved = act[hi].copy()
    c = moved[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    ang, mag = rng.uniform(0, 2 * np.pi, len(hi)), rng.uniform(0.02, 0.06, len(hi))
    c[np.arange(len(hi)), rng.integers(0, 3, len(hi)), :2] += np.c_[mag * np.cos(ang), mag * np.sin(ang)]
    moved[:, ROBOT_DIM:ROBOT_DIM + 21] = c.reshape(len(hi), -1)
    sd = surprise_scores(pred[hi], moved)
    out = dict(checkpoint_id=ens.checkpoint_id, alpha=alpha, n_cal=len(ci), n_heldout=len(hi), calibration=cal,
               heldout=dict(false_alarm=float((s[hi] > thr).mean()),
                            per_phase={n: float((s[hi] > thr)[ph[hi] == k].mean()) for k, n in enumerate(PHASES)
                                       if (ph[hi] == k).any()}),
               injected=dict(detection=float((sd > thr).mean())))
    (P["results"] / "conformal.json").write_text(json.dumps(out, indent=1))
    (P["results"] / "surprise_threshold.json").write_text(json.dumps(dict(
        threshold_m=cal["pooled"], percentile=100 * (1 - alpha), n_windows=len(ci), median_m=float(np.median(s[ci])),
        checkpoint_id=ens.checkpoint_id)))
    print(json.dumps(dict(thresholds_mm={k: round(1000 * v, 1) for k, v in cal["thresholds"].items()}, n=cal["n"],
                          heldout=out["heldout"], injected=out["injected"]), indent=1))


if __name__ == "__main__":
    main()
