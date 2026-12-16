"""Fine-tune the v3 world model on hardware episodes (real arm, or Mock hardware standing in for it).

    python scripts/finetune_v3.py --data data/real/episodes --tag real

Compares on held-out hardware episodes: (a) the simulation model, (b) every member fine-tuned on equal amounts of
simulation and hardware samples, (c) the simulation model plus a learned correction. Whole episodes are split: 70 %
training, 15 % validation (early stopping and choice), 15 % test (reported). The simulation checkpoint is never overwritten.
Writes checkpoints/v3/<tag>.pt (or <tag>_residual.pt) and results/v3/real/finetune_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v2 import hw_windows, metrics  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402
from visor.models.residual import train_residual  # noqa: E402
from visor.train.train_v3 import load_branch, train  # noqa: E402

SEEN = np.array([0, 0, 0, 1, 1, 1], np.float32)          # observation age 0, visible: hardware windows do not record them


def as_v3(W: dict) -> dict:
    X = np.concatenate([W["X"], np.tile(SEEN, (len(W["X"]), 1))], 1).astype(np.float32)
    return dict(X=X, Xg=W["X"], A=W["A"], Y8=W["Y8"], Y16=W["Y16"], E=W["E"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/real/episodes")
    ap.add_argument("--sim", nargs="*", default=["data/v3/branch_r0"])
    ap.add_argument("--base", default="checkpoints/v3/default.pt")
    ap.add_argument("--tag", default="real")
    ap.add_argument("--minutes", type=float, default=2.0)
    a = ap.parse_args()
    files = sorted(Path(a.data).glob("ep_*.npz"))
    W = {s: hw_windows(files, s) for s in ("train", "val", "test")}
    if any(v is None for v in W.values()):
        sys.exit(f"{len(files)} episodes in {a.data} do not fill a training, validation and test split")
    base = WorldModelEnsemble.load(a.base)
    sim = load_branch(a.sim, ("train",))["train"]
    n = len(W["train"]["X"])
    pick = np.random.default_rng(0).choice(len(sim["X"]), n, replace=False)
    hw = as_v3(W["train"])
    keys = ("X", "Xg", "A", "Y8", "Y16", "E")
    D = dict(train={k: np.concatenate([sim[k][pick], hw[k]]).astype(np.float32) for k in keys},
             val={k: v.astype(np.float32) for k, v in as_v3(W["val"]).items()})
    ft = train(base.kind, base.mcfg, D, members=len(base.members), minutes=a.minutes, epochs=40, bs=256, lr=3e-4, init=base, seed0=5000)
    rs = train_residual(base, W["train"], W["val"])
    M = {"sim_only": base, "finetune": ft, "residual": rs}
    res = dict(data=a.data, episodes=len(files), windows={k: len(v["X"]) for k, v in W.items()}, base_checkpoint=base.checkpoint_id,
               time=time.strftime("%F %T"), val={k: metrics(m, W["val"]) for k, m in M.items()}, test={k: metrics(m, W["test"]) for k, m in M.items()})
    choice = min(M, key=lambda k: res["val"][k]["moving_cube_err_mm_h16"] or 1e9)
    res["chosen_on_validation"] = choice
    out = Path("checkpoints/v3") / (f"{a.tag}_residual.pt" if choice == "residual" else f"{a.tag}.pt")
    M[choice].save(out if choice == "residual" else str(out))
    Path("results/v3/real").mkdir(parents=True, exist_ok=True)
    Path(f"results/v3/real/finetune_{a.tag}.json").write_text(json.dumps(res, indent=1))
    for s in ("val", "test"):
        for k, m in res[s].items():
            print(f"{s:5s}{k:9s} moving cube +16 {m['moving_cube_err_mm_h16'] or float('nan'):6.1f} mm   gripper +16 {m['gripper_err_mm_h16']:5.1f} mm")
    print("chosen on validation:", choice, "->", out)


if __name__ == "__main__":
    main()
