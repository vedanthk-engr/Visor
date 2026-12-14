"""Surprise threshold = 95th percentile of the world model's +8-step prediction error on VALIDATION episodes
(same metric as the runtime monitor: max over cubes of position error + 0.03 * held mismatch)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from visor.paths import load_config, paths
from visor.data.dataset import CUBE_DIM, ROBOT_DIM
from visor.eval.wm_eval import collect_test_windows
from visor.models.ensemble import WorldModelEnsemble

def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"); P = paths(cfg)
    index = json.load(open(P["data"] / "index.json"))
    ens = WorldModelEnsemble.load(str(P["checkpoints"] / "default.pt"))
    W = collect_test_windows(index, "val", stride=4)
    p = ens.predict(W["S"], W["ch1"] - W["q"][:, None])
    pc = p["state8"][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    ac = W["S8"][:, ROBOT_DIM:ROBOT_DIM + 21].reshape(-1, 3, CUBE_DIM)
    # runtime sees perceived states (~1-2 mm noise): add the same noise to the "actual" side
    rng = np.random.default_rng(0)
    noisy = ac[:, :, :3] + rng.normal(0, 0.0015, ac[:, :, :3].shape)
    err = np.max(np.linalg.norm(pc[:, :, :3] - noisy, axis=-1) + 0.03 * np.abs(pc[:, :, 3] - ac[:, :, 3]), axis=1)
    q = cfg["planner"]["surprise_percentile"]
    thr = float(np.percentile(err, q))
    out = dict(threshold_m=thr, percentile=q, n_windows=int(len(err)), median_m=float(np.median(err)),
               checkpoint_id=ens.checkpoint_id)
    json.dump(out, open(P["results"] / "surprise_threshold.json", "w"), indent=1)
    print(out)

if __name__ == "__main__":
    main()
