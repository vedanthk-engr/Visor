"""Prediction evidence on HARDWARE logs (real arm later; Mock hardware now).

No counterfactuals are possible on a real arm, so this checks the executed chunks only: at every recorded window the
world model predicts +8 / +16 from the logged (perceived) state and the executed targets, and is compared with what
the encoders and the camera recorded afterwards.

    python scripts/prediction_evidence_real.py --data data/real/episodes [--ckpt checkpoints/v3/default.pt]
Writes results/v3/prediction_evidence_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_v2 import hw_windows, metrics  # noqa: E402
from visor.models.ensemble import WorldModelEnsemble  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real/episodes")
    ap.add_argument("--ckpt", default="checkpoints/v3/default.pt")
    ap.add_argument("--tag", default="real")
    a = ap.parse_args()
    files = sorted(Path(a.data).glob("ep_*.npz"))
    wm = WorldModelEnsemble.load(a.ckpt)
    res = {"data": a.data, "checkpoint": wm.checkpoint_id, "n_episodes": len(files)}
    for split in ("train", "val", "test"):
        W = hw_windows(files, split)
        if W is not None:
            res[split] = metrics(wm, W)
    Path(f"results/v3/prediction_evidence_{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
