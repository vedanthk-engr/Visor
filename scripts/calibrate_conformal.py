"""Upgrade E: per-phase split-conformal surprise thresholds.

Validation windows (never test) are split by episode into a calibration half and a held-out half. Reports the
held-out false-alarm rate per phase and the detection rate of injected disturbances (a random cube displaced by
2-6 cm in the +8 outcome, as when a cube is pushed or slips), for the pooled 95th-percentile threshold (v1/v2
baseline) and the per-phase conformal thresholds. Writes results/v3/conformal.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.dataset import CUBE_DIM, ROBOT_DIM  # noqa: E402
from visor.eval.wm_eval import collect_test_windows  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.paths import load_config, paths  # noqa: E402
from visor.planning.conformal import PHASES, calibrate, phase_of, surprise_scores  # noqa: E402


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    P = paths(cfg)
    alpha = float(cfg.get("upgrades", {}).get("conformal_alpha", 0.05))
    index = json.load(open(P["data"] / "index.json"))
    ens = WorldModelEnsemble.load(str(P["checkpoints"] / "default.pt"))
    W = collect_test_windows(index, "val", stride=4)
    pred8 = ens.predict(W["S"], W["ch1"] - W["q"][:, None])["state8"]
    rng = np.random.default_rng(0)
    act = W["S8"].copy()
    ac = act[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    ac[:, :, :3] += rng.normal(0, 0.0015, ac[:, :, :3].shape)        # perception noise at runtime
    act[:, ROBOT_DIM:ROBOT_DIM + 21] = ac.reshape(len(act), -1)
    scores = surprise_scores(pred8, act)
    ph = phase_of(W["S"])
    # split by episode boundaries approximated by contiguous blocks (windows are stored episode by episode)
    n = len(scores)
    blocks = np.array_split(np.arange(n), 20)
    cal_idx = np.concatenate(blocks[0::2])
    ho_idx = np.concatenate(blocks[1::2])
    cal = calibrate(scores[cal_idx], ph[cal_idx], alpha)
    # injected disturbances on held-out windows
    dist = act[ho_idx].copy()
    dc = dist[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    which = rng.integers(0, 3, len(dist))
    ang = rng.uniform(0, 2 * np.pi, len(dist))
    mag = rng.uniform(0.02, 0.06, len(dist))
    dc[np.arange(len(dist)), which, 0] += mag * np.cos(ang)
    dc[np.arange(len(dist)), which, 1] += mag * np.sin(ang)
    dist[:, ROBOT_DIM:ROBOT_DIM + 21] = dc.reshape(len(dist), -1)
    s_dist = surprise_scores(pred8[ho_idx], dist)
    pooled95 = float(np.percentile(scores[cal_idx], 95))

    def rates(thr_vec):
        fa = scores[ho_idx] > thr_vec
        det = s_dist > thr_vec
        out = dict(false_alarm=float(fa.mean()), detection=float(det.mean()))
        for k, name in enumerate(PHASES):
            m = ph[ho_idx] == k
            if m.any():
                out[name] = dict(n=int(m.sum()), false_alarm=float(fa[m].mean()), detection=float(det[m].mean()))
        return out

    thr_phase = np.array([cal["thresholds"][p] for p in PHASES])[ph[ho_idx]]
    res = dict(checkpoint_id=ens.checkpoint_id, alpha=alpha, n_cal=int(len(cal_idx)), n_heldout=int(len(ho_idx)),
               calibration=cal,
               heldout=dict(pooled_p95=dict(threshold=pooled95, **rates(np.full(len(ho_idx), pooled95))),
                            conformal_per_phase=rates(thr_phase)),
               injected="one random cube displaced 2-6 cm in the +8 outcome")
    json.dump(res, open(P["results"] / "conformal.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
