"""Calibrate one candidate world model on held-out episodes: event probabilities, collision veto, surprise thresholds.

    python scripts/calibrate_v4.py --ckpt checkpoints/v4/cand/NAME.pt --dirs data/v4/overhead_wrist/r0 --out DIR

* events.json      raw network output -> observed frequency (isotonic, validation episodes) and the collision veto: the
                   lowest probability above which at most 5 % of the harmless candidates lie. Checked on the test episodes.
* conformal.json / surprise_threshold.json   surprise threshold per phase (alpha from config.yaml)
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
from visor.paths import load_config  # noqa: E402
from visor.planning.conformal import PHASES, calibrate, phase_of, surprise_scores  # noqa: E402
from visor.planning.event_calibration import EVENTS, EventCalibration  # noqa: E402
from visor.train.train_v3 import load_branch, predict_all  # noqa: E402


def reliability(p, y, bins: int = 10) -> dict:
    e = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    rows = [dict(p=float(p[k == i].mean()), freq=float(y[k == i].mean()), n=int((k == i).sum())) for i in range(bins) if (k == i).any()]
    return dict(bins=rows, ece=float(sum(r["n"] * abs(r["p"] - r["freq"]) for r in rows) / len(p)), brier=float(np.mean((p - y) ** 2)))


def calibrate_events(pv, ev, pt, et, fpr: float = 0.05) -> dict:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    maps, rep = {}, {}
    for i, n in enumerate(EVENTS):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(pv[:, i], ev[:, i])
        x = np.unique(np.r_[0, np.quantile(pv[:, i], np.linspace(0, 1, 60)), np.linspace(0, 1, 41), 1])
        y = 0.998 * iso.predict(x) + 0.002 * x                 # strictly increasing: the ranking of candidates is kept
        maps[n] = dict(x=[round(float(v), 6) for v in x], y=[round(float(v), 6) for v in y])
        cal = np.interp(pt[:, i], x, y)
        rep[n] = dict(auroc=float(roc_auc_score(et[:, i], pt[:, i])), positives=int(et[:, i].sum()), raw=reliability(pt[:, i], et[:, i]),
                      calibrated=reliability(cal, et[:, i]))
    c = EventCalibration(maps)
    v, t = c(pv)[:, 2], c(pt)[:, 2]
    veto = float(np.quantile(v[ev[:, 2] < 0.5], 1 - fpr))
    rep["collision"].update(veto=veto, recall=float((t[et[:, 2] > 0.5] > veto).mean()), false_veto=float((t[et[:, 2] < 0.5] > veto).mean()),
                            recall_at_half=float((pt[et[:, 2] > 0.5, 2] > 0.5).mean()))
    return dict(maps=maps, veto=veto, report=rep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alpha = float(load_config()["upgrades"].get("conformal_alpha", 0.05))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ens = WorldModelEnsemble.load(a.ckpt)
    D = load_branch(a.dirs, ("val", "test"), dim=ens.dim)
    P = {s: predict_all(ens, d["X"], d["A"]) for s, d in D.items()}
    plan = {s: d["kind"] != "bump" for s, d in D.items()}      # what the planner really proposes
    ev = calibrate_events(P["val"]["events"][plan["val"]], D["val"]["E"][plan["val"]], P["test"]["events"][plan["test"]], D["test"]["E"][plan["test"]])
    b = ~plan["test"]
    t = EventCalibration(ev["maps"])(P["test"]["events"][b])[:, 2]
    y = D["test"]["E"][b][:, 2] > 0.5
    ev["report"]["collision_bent_candidates"] = dict(n=int(b.sum()), recall=float((t[y] > ev["veto"]).mean()), false_veto=float((t[~y] > ev["veto"]).mean()))
    ev["checkpoint_id"] = ens.checkpoint_id
    (out / "events.json").write_text(json.dumps(ev, indent=1))

    # surprise thresholds: executed actions only, calibrated on validation and checked on test episodes
    S = {}
    rng = np.random.default_rng(0)
    for s, d in D.items():
        m = d["src"] == 0
        act = d["Y8"][m].copy()
        act[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[:, :, :3] += rng.normal(0, 0.0015, (len(act), 3, 3))
        S[s] = (P[s]["state8"][m], act, phase_of(d["X"][m][:, :36]))
    s = surprise_scores(S["val"][0], S["val"][1])
    cal = calibrate(s, S["val"][2], alpha)
    pr, act, ph = S["test"]
    thr = np.array([cal["thresholds"][p] for p in PHASES])[ph]
    st = surprise_scores(pr, act)
    moved = act.copy()
    c = moved[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    n = len(moved)
    ang, mag = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.02, 0.06, n)
    c[np.arange(n), rng.integers(0, 3, n), :2] += np.c_[mag * np.cos(ang), mag * np.sin(ang)]
    moved[:, ROBOT_DIM:ROBOT_DIM + 21] = c.reshape(n, -1)
    con = dict(checkpoint_id=ens.checkpoint_id, alpha=alpha, n_cal=len(s), n_heldout=n, calibration=cal,
               heldout=dict(false_alarm=float((st > thr).mean()), per_phase={q: float((st > thr)[ph == k].mean()) for k, q in enumerate(PHASES) if (ph == k).any()}),
               injected=dict(detection=float((surprise_scores(pr, moved) > thr).mean())))
    (out / "conformal.json").write_text(json.dumps(con, indent=1))
    (out / "surprise_threshold.json").write_text(json.dumps(dict(threshold_m=cal["pooled"], percentile=100 * (1 - alpha), n_windows=len(s),
                                                                 median_m=float(np.median(s)), checkpoint_id=ens.checkpoint_id)))
    r = ev["report"]
    print("collision:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["collision"].items() if k not in ("raw", "calibrated")},
          "ECE raw %.3f -> %.3f" % (r["collision"]["raw"]["ece"], r["collision"]["calibrated"]["ece"]), "bent:", r["collision_bent_candidates"])
    print("surprise mm:", {k: round(1000 * v, 1) for k, v in cal["thresholds"].items()}, "false alarm %.3f detection %.3f" % (con["heldout"]["false_alarm"], con["injected"]["detection"]))


if __name__ == "__main__":
    main()
