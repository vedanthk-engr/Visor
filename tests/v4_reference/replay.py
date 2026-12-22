"""Replays 10 validation scenes per camera mode with the frozen v4 system and writes everything that must never change.

    python tests/v4_reference/replay.py OUT.json [overhead_wrist,overhead_only] [seed,seed,...]

``reference.json`` was recorded on the ``v4-final`` tag before any v5 change (``tests/test_v4_regression.py`` compares
the current tree against it). It uses only the frozen v4 configuration (``checkpoints/frozen/v4/config.yaml``) and the
frozen model sets, so every v5 feature must stay off unless its config key is present.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

os.environ["VISOR_PROFILE"] = "v4"
os.environ.setdefault("VISOR_QUIET", "1")
sys.path.insert(0, os.getcwd())
CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]
SEEDS = list(range(850000, 850010))
MODES = ["overhead_wrist", "overhead_only"]


def run_mode(mode: str, seeds) -> dict:
    import numpy as np
    import torch
    import yaml
    torch.set_num_threads(1)
    from visor.models.ensemble import WorldModelEnsemble
    from visor.modes import find_pack
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    cfg = yaml.safe_load(open("checkpoints/frozen/v4/config.yaml", encoding="utf-8"))
    cfg["camera_mode"] = mode
    pack = find_pack(cfg, mode, "frozen")
    c = pack.config(cfg)
    wm = WorldModelEnsemble.load(pack.wm)
    fb = None
    if mode == "overhead_wrist":
        o = find_pack(cfg, "overhead_only", "frozen")
        fb = (o.config(cfg), WorldModelEnsemble.load(o.wm))
    sc = Scene()
    res = {}
    for k, seed in enumerate(seeds):
        ids, acts = [], []
        ag = VisorAgent(sc, c, wm, mode="full", seed=seed + 17)
        if fb is not None:
            ag.fallback = fb
        ag.on_decision = lambda a, best, info, obs, g: ids.append([int(best.id), best.kind, int(best.cube), int(best.bin)])
        step = sc.step
        sc.step = lambda t: (acts.append(np.asarray(t, np.float64).copy()), step(t))[1]
        try:
            s = ag.run_episode(sample_scene(seed, CONDS[(seed - SEEDS[0]) % 6], make_reach_check(sc)))
        finally:
            del sc.step
        A = np.array(acts)
        res[f"{mode}:{seed}"] = dict(condition=CONDS[(seed - SEEDS[0]) % 6], chosen=ids, n_actions=len(A),
                                     actions_sha256=hashlib.sha256(A.tobytes()).hexdigest(),
                                     success=bool(s["success"]), cubes=int(s["cubes_correct"]), plan_steps=int(s["plan_steps"]),
                                     retries=int(s["retries"]), collisions=int(s["collisions"]), surprises=int(s["surprises"]),
                                     stalls=int(s["stalls"]), sim_time=float(s["sim_time_s"]).hex())
        print(mode, seed, s["success"], len(ids), res[f"{mode}:{seed}"]["actions_sha256"][:12], flush=True)
    return res


def _one(args):
    return run_mode(*args)


def main(out: str, modes=MODES, seeds=SEEDS) -> None:
    from multiprocessing import Pool
    with Pool(len(modes)) as p:
        parts = p.map(_one, [(m, seeds) for m in modes])
    res = {}
    for d in parts:
        res.update(d)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else MODES,
         [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else SEEDS)
