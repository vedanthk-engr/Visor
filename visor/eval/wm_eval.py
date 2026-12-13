"""Held-out evaluation of the world model (test episodes only)."""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

from visor.data.dataset import CUBE_DIM, EVENTS, H, ROBOT_DIM, episode_arrays, events_in_window


def _cubes(S):
    return S[..., ROBOT_DIM:ROBOT_DIM + 21].reshape(*S.shape[:-1], 3, CUBE_DIM)


def collect_test_windows(index: dict, split: str = "test", stride: int = 4, source: str | None = None):
    """Windows with 32 future steps so we can also evaluate the chained H=32 rollout."""
    rows = []
    for e in index["episodes"]:
        if e["split"] != split or (source and e.get("source", "expert") != source):
            continue
        with np.load(e["file"], allow_pickle=False) as z:
            ep = episode_arrays(z)
        T = ep["T"]
        for t in range(0, T - 2 * H + 1, stride):
            rows.append(dict(S=ep["S"][t], S8=ep["S"][t + 8], S16=ep["S"][t + 16], S32=ep["S"][t + 32],
                             q=ep["q"][t], ch1=ep["target"][t:t + 16], ch2=ep["target"][t + 16:t + 32],
                             E=events_in_window(ep["held"], ep["in_bin"], ep["collision"], t),
                             cond=e["condition"]))
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "cond"}
    out["cond"] = np.array([r["cond"] for r in rows])
    return out


def held_follow_baseline(S, chunk, h, fk):
    """Held cube follows the gripper (FK of the commanded target); others stay still."""
    c = _cubes(S)[:, :, :3].copy()
    held = _cubes(S)[:, :, 3] > 0.5
    for n in np.flatnonzero(held.any(1)):
        g_now = S[n, 6:9]
        g_next = fk(chunk[n, h - 1, :5])
        c[n, held[n]] += (g_next - g_now)
    return c


def evaluate(ens, W: dict, fk, label: str = "") -> dict:
    S = W["S"]
    a1 = W["ch1"] - W["q"][:, None]
    p = ens.predict(S, a1)
    res = {"model": ens.kind, "n_windows": int(len(S)), "params": ens.n_params, "ensemble": len(ens.members)}
    truth = {8: _cubes(W["S8"])[:, :, :3], 16: _cubes(W["S16"])[:, :, :3], 32: _cubes(W["S32"])[:, :, :3]}
    now = _cubes(S)[:, :, :3]
    pred = {8: _cubes(p["state8"])[:, :, :3], 16: _cubes(p["state16"])[:, :, :3]}
    roll = ens.rollout(S, [W["ch1"], W["ch2"]], W["q"])
    pred[32] = _cubes(roll[1])[:, :, :3]
    base_follow = {8: held_follow_baseline(S, W["ch1"], 8, fk), 16: held_follow_baseline(S, W["ch1"], 16, fk)}
    base_follow[32] = held_follow_baseline(S, np.concatenate([W["ch1"], W["ch2"]], 1), 32, fk)
    res["pos_error_mm"] = {}
    for h in (8, 16, 32):
        moving = np.linalg.norm(truth[h] - now, axis=-1) > 0.005
        e_m = np.linalg.norm(pred[h] - truth[h], axis=-1) * 1000
        e_0 = np.linalg.norm(now - truth[h], axis=-1) * 1000
        e_f = np.linalg.norm(base_follow[h] - truth[h], axis=-1) * 1000
        res["pos_error_mm"][f"H{h}"] = dict(
            all=dict(model=float(e_m.mean()), nothing_moves=float(e_0.mean()), held_follows_fk=float(e_f.mean())),
            moving=dict(model=float(e_m[moving].mean()), nothing_moves=float(e_0[moving].mean()),
                        held_follows_fk=float(e_f[moving].mean()), n=int(moving.sum())))
    # events
    res["events"] = {}
    for k, name in enumerate(EVENTS):
        y = W["E"][:, k]
        sc = p["events"][:, k]
        r = dict(positives=int(y.sum()), accuracy=float(accuracy_score(y > 0.5, sc > 0.5)))
        r["auroc"] = float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else None
        res["events"][name] = r
    # flags
    held_t = _cubes(W["S16"])[:, :, 3] > 0.5
    corr_t = _cubes(W["S16"])[:, :, 4] > 0.5
    res["held_acc_H16"] = float(((_cubes(p["state16"])[:, :, 3] > 0.5) == held_t).mean())
    res["in_correct_bin_acc_H16"] = float(((_cubes(p["state16"])[:, :, 4] > 0.5) == corr_t).mean())
    # calibration: ensemble spread vs actual error (per window, mean over cubes)
    err16 = np.linalg.norm(pred[16] - truth[16], axis=-1).mean(-1)
    rho, pv = spearmanr(p["pos_std"], err16)
    res["calibration"] = dict(spearman_uncertainty_vs_error=float(rho), p_value=float(pv))
    # per-condition H16 error on moving cubes
    res["per_condition_H16_moving_mm"] = {}
    for c in np.unique(W["cond"]):
        m = W["cond"] == c
        moving = np.linalg.norm(truth[16][m] - now[m], axis=-1) > 0.005
        e = np.linalg.norm(pred[16][m] - truth[16][m], axis=-1)[moving] * 1000
        res["per_condition_H16_moving_mm"][str(c)] = float(e.mean()) if len(e) else None
    res["_scatter"] = dict(unc=p["pos_std"].tolist(), err=err16.tolist())
    return res


def score_for_selection(r: dict) -> float:
    """Lower is better: moving-cube H16 error (mm) - 20 * mean event AUROC."""
    aucs = [v["auroc"] for v in r["events"].values() if v["auroc"] is not None]
    return r["pos_error_mm"]["H16"]["moving"]["model"] - 20 * float(np.mean(aucs))
