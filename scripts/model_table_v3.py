"""Stage 3 tables: held-out metrics of every v3 world model and the closed-loop selection table.

    python scripts/model_table_v3.py      -> results/v3/world_model_eval.json, results/v3/model_selection.csv

+8 and +16 come from results/v3/wm_eval (train_v3.py). +32 is computed here: two chained 16-step predictions over the
actions that were really executed in held-out test episodes, against the true state 32 control steps later. Open loop:
the second prediction starts from the first one's output.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.data.dataset import CUBE_DIM, ROBOT_DIM, STATE_DIM  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.train.train_v3 import split_of  # noqa: E402

OUT = Path("results/v3")
MODELS = ["flat256_r0", "flat512_r0", "oc96_r0", "oc128_r0", "flat512_r1", "oc96_r1", "oc128_r1", "flat512_r1h", "oc96_r1h", "oc128_r1h"]
VAL = {m: f"r4_{m}" for m in MODELS}


def windows(dirs: list[str]):
    """(perceived state, actions 0-16, actions 16-32, true state at 0, true state at 32) from consecutive decisions."""
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("ep_*.npz")):
            with np.load(f, allow_pickle=False) as z:
                if split_of(json.loads(str(z["meta"]))["seed"]) != "test":
                    continue
                m = z["src"] == 0
                X, Xg, A, Y8 = z["X"][m], z["Xg"][m], z["A"][m], z["Y8"][m]
            ch = A + X[:, None, :6]                      # absolute joint targets
            # consecutive = the state after 8 steps of chunk k is the state decision k+1 was taken in
            link = np.abs(Y8[:-1, :6] - Xg[1:, :6]).max(1) < 0.02
            for k in range(0, len(X) - 4, 2):
                if link[k:k + 4].all():
                    rows.append((X[k], np.r_[ch[k][:8], ch[k + 1][:8]], np.r_[ch[k + 2][:8], ch[k + 3][:8]], Xg[k][:STATE_DIM], Xg[k + 4][:STATE_DIM]))
    return [np.stack(x).astype(np.float32) for x in zip(*rows)]


def h32(ens: WorldModelEnsemble, W) -> dict:
    X, a1, a2, g0, g32 = W
    dim = STATE_DIM + (6 if ens.mcfg.get("perc_feats") else 0)
    c = lambda S: S[:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)[..., :3]
    s = X[:, :dim]
    p1 = ens.predict(s, a1 - s[:, None, :6])["state16"]
    s2 = np.concatenate([p1, s[:, STATE_DIM:]], 1).astype(np.float32)
    p2 = ens.predict(s2, a2 - s2[:, None, :6])["state16"]
    mv = np.linalg.norm(c(g32) - c(g0), axis=-1) > 0.005
    e = 1000 * np.linalg.norm(c(p2) - c(g32), axis=-1)
    n = 1000 * np.linalg.norm(c(X) - c(g32), axis=-1)
    return dict(moving_mm=float(e[mv].mean()), moving_median_mm=float(np.median(e[mv])), nothing_moves_mm=float(n[mv].mean()),
                windows=len(X), n_moving=int(mv.sum()))


def main() -> None:
    W = windows(["data/v3/branch_r0", "data/v3/branch_r1"])
    ev, rows = {}, []
    sel = "oc96_r0"
    for m in MODELS:
        f = OUT / "wm_eval" / f"{m}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        both = OUT / "wm_eval" / f"{m}_on_all.json"          # round 0 models scored on the same held-out episodes as the rest
        if both.exists():
            d = dict(d, val=(b := json.loads(both.read_text()))["val"], test=b["test"])
        ens = WorldModelEnsemble.load(f"checkpoints/v3/{m}.pt")
        ev[m] = dict(checkpoint_id=d["checkpoint_id"], data=d["data"], train_seconds=d.get("train_seconds"), params_per_member=d["test"]["params"],
                     members=d["test"]["members"], test=dict(d["test"], H32=h32(ens, W)), val=d["val"])
        r = dict(model=m, data="+".join(Path(x).name[-2:] for x in d["data"]), surprise_replay=m.endswith("h"), params_per_member=d["val"]["params"],
                 val_H16_mm=round(d["val"]["H16"]["moving_mm"], 2), test_H32_mm=round(ev[m]["test"]["H32"]["moving_mm"], 2),
                 auroc_drop=round(d["val"]["auroc"]["drop"], 3), auroc_collision=round(d["val"]["auroc"]["collision"], 3))
        v = OUT / "val" / f"{VAL[m]}.json"
        if v.exists():
            S = {k: x["full"] for k, x in json.loads(v.read_text())["summary"].items()}
            r.update({f"{k}_scenes": f"{x['success']}/{x['n']}" for k, x in S.items()}, scenes=sum(x["success"] for x in S.values()),
                     cubes=sum(x["cubes"] for x in S.values()), collision_steps=sum(x["collisions"] for x in S.values()))
        r["selected"] = "planner" if m == sel else "best flat (compared in the test)" if m == "flat512_r1" else ""
        rows.append(r)
        print(r)
    (OUT / "world_model_eval.json").write_text(json.dumps(dict(
        objective="Huber loss on the state change at +8 and +16 + cross-entropy on held, sorted and 4 events", action_representation=
        "16 joint-target changes (20 Hz) relative to the current joints", normalization="per-feature mean/std of the training split",
        split="whole episodes: 85 % train, 7.5 % validation, 7.5 % test", selected=sel, models=ev), indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "model_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "selected.json").write_text(json.dumps(dict(planner=sel, alternative="flat512_r1", rule="most scenes fully sorted over the three "
                                                       "closed-loop validation sets (98 scenes), then most cubes"), indent=1))


if __name__ == "__main__":
    main()
