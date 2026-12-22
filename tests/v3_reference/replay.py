"""Replays 10 validation scenes with the frozen v3 system and writes everything that must never change.

    python tests/v3_reference/replay.py OUT.json      # run from the root of any checkout (v3-final or newer)

Runs on a checkout of the ``v3-final`` tag (that is how ``reference.json`` was recorded) and on the current tree
(``tests/test_v3_regression.py``). Only interfaces that exist in both are used.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

os.environ["VISOR_PROFILE"] = "v3"        # newer trees: v3's scene, camera and perception (unknown to v3 itself)
sys.path.insert(0, os.getcwd())
CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
SEEDS = list(range(850000, 850010))


def main(out: str, seeds=SEEDS) -> None:
    import numpy as np
    import torch
    import yaml
    torch.set_num_threads(1)
    from visor.models.ensemble import WorldModelEnsemble
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    cfg = yaml.safe_load(open("checkpoints/frozen/v3/config.yaml", encoding="utf-8"))
    cfg["camera_mode"] = "overhead_only"
    cfg["upgrades"]["touch_ckpt"] = "checkpoints/frozen/v3/touch.pt"
    wm = WorldModelEnsemble.load("checkpoints/frozen/v3/visor_wm.pt")
    sc = Scene()
    res = {}
    for k, seed in enumerate(seeds):
        ids, acts = [], []
        ag = VisorAgent(sc, cfg, wm, mode="full", seed=seed + 17)
        ag.on_decision = lambda a, best, info, obs, g: ids.append([int(best.id), best.kind, int(best.cube), int(best.bin)])
        step = sc.step
        sc.step = lambda t: (acts.append(np.asarray(t, np.float64).copy()), step(t))[1]
        try:
            s = ag.run_episode(sample_scene(seed, CONDS[k % 6], make_reach_check(sc)))
        finally:
            del sc.step
        A = np.array(acts)
        res[str(seed)] = dict(condition=CONDS[k % 6], chosen=ids, n_actions=len(A),
                              actions_sha256=hashlib.sha256(A.tobytes()).hexdigest(),
                              actions_every_50=[[float(v).hex() for v in a] for a in A[::50]],
                              success=bool(s["success"]), cubes=int(s["cubes_correct"]), plan_steps=int(s["plan_steps"]),
                              retries=int(s["retries"]), collisions=int(s["collisions"]), surprises=int(s["surprises"]),
                              stalls=int(s["stalls"]), sim_time=float(s["sim_time_s"]).hex(),
                              cube_rel_bin_mm=s["end"]["cube_rel_bin_mm"])
        print(seed, s["success"], len(ids), res[str(seed)]["actions_sha256"][:12], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], SEEDS if len(sys.argv) < 3 else [int(x) for x in sys.argv[2].split(",")])
