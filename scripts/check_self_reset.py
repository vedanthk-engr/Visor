"""P7: sort a validation scene, then un-sort it with control/self_reset.py. Writes results/v3/self_reset.json.

    python scripts/check_self_reset.py [--n 10]
Ground truth (Scene) decides whether the bins are empty afterwards.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def one(seed: int) -> dict:
    import torch
    torch.set_num_threads(1)
    from visor.control.self_reset import SelfReset
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    sc = Scene()
    ag = VisorAgent(sc, load_config("config.yaml"), None, mode="scripted", seed=seed)
    r = ag.run_episode(sample_scene(seed, "standard", make_reach_check(sc)))
    try:
        s = SelfReset(ag, seed).run()
    except Exception as e:                                  # a crash is a failed reset, and is reported as one
        s = dict(error=f"{type(e).__name__}: {e}")
    left = int(sc.in_bin().any(1).sum())
    return dict(seed=seed, sorted=r["cubes_correct"], cubes_left_in_bins=left, held=bool(sc.held().any()),
                emptied=left == 0 and not sc.held().any(), routine=s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    with Pool(8) as p:
        R = p.map(one, [990000 + 10 * k for k in range(a.n)], chunksize=1)
    out = dict(scenes=a.n, bins_emptied=sum(r["emptied"] for r in R), cubes_sorted=sum(r["sorted"] for r in R),
               cubes_taken_out=sum(r["sorted"] - min(r["sorted"], r["cubes_left_in_bins"]) for r in R), results=R)
    Path("results/v3/self_reset.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "results"})
    for r in R:
        print(r["seed"], r["sorted"], r["cubes_left_in_bins"], r["held"], str(r["routine"])[:120])
