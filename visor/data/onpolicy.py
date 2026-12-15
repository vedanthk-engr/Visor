"""On-policy data aggregation (DAgger-style): record the planner's own experience in the
same per-control-step format as the expert episodes, so the world model also learns the
states the planner actually visits (e.g. grasps attempted at the wrong height)."""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np


class StepRecorder:
    def __init__(self):
        self.rec = {k: [] for k in ["time", "q", "target", "cube_pos", "cube_yaw", "held", "in_bin", "collision",
                                    "grasp_pos", "jaw_cmd", "qvel", "act_force", "jaw_contact"]}

    def before(self, sc) -> None:
        gt = sc.gt_state()
        r = self.rec
        r["time"].append(gt["time"])
        r["q"].append(gt["joints"])
        r["cube_pos"].append(sc.world_to_base(gt["cube_pos"]))
        r["cube_yaw"].append(gt["cube_yaw"] - sc.cfg.base[2])
        r["held"].append(gt["held"])
        r["in_bin"].append(gt["in_bin"])
        r["grasp_pos"].append(sc.world_to_base(gt["grasp_pos"]))
        r["jaw_cmd"].append(sc.ctrl[5])
        r["qvel"].append(sc.d.qvel[:6].copy())
        r["act_force"].append(sc.actuator_force())
        r["jaw_contact"].append(sc.jaw_contact_type())
        self._sc = sc

    def after(self, target, info) -> None:
        self.rec["target"].append(np.asarray(target, float))
        self.rec["collision"].append(bool(info["collision"]))

    def arrays(self, sc) -> dict:
        self.before(sc)  # final state
        n = len(self.rec["target"])
        out = {k: np.array(v) for k, v in self.rec.items()}
        assert len(out["q"]) == n + 1
        return out


_W = {}


def _init(cfg, ckpt):
    import torch

    torch.set_num_threads(1)
    from visor.models.ensemble import WorldModelEnsemble
    from visor.sim.scene import Scene

    _W["cfg"], _W["sc"], _W["wm"] = cfg, Scene(), WorldModelEnsemble.load(ckpt)


def _job(args):
    seed, cond, idx, out_dir, eps = args
    path = Path(out_dir) / f"ep_{idx:04d}.npz"
    if path.exists():
        return None
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check

    try:
        cfg = dict(_W["cfg"])
        cfg["planner"] = dict(cfg["planner"], max_plan_steps=80, early_look=False)
        sc = _W["sc"]
        agent = VisorAgent(sc, cfg, _W["wm"], mode="full", seed=seed)
        agent.explore_eps = eps
        scfg = sample_scene(seed, cond, make_reach_check(sc))
        rec = StepRecorder()  # wiggle steps bypass _exec, so the record is contiguous from the first planned step
        agent.recorder = rec
        s = agent.run_episode(scfg, episode_id=idx)
        arr = rec.arrays(sc)
        meta = dict(seed=seed, condition=cond, scene_config=scfg.to_dict(), scene_config_id=scfg.config_id(),
                    success=s["success"], n_sorted=s["cubes_correct"], steps=len(arr["target"]), source="on_policy",
                    explore_eps=eps, collisions=s["collisions"], estops=s["estops"], true_base=scfg.base)
        arr["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arr)
        return meta
    except Exception:
        traceback.print_exc()
        return dict(seed=seed, condition=cond, error=True)


def collect_on_policy(cfg, ckpt, n, out_dir="data/episodes_onpolicy", seed0=200000, eps=0.2, workers=None):
    from multiprocessing import Pool

    from visor.data.collect import plan_episodes

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plan = plan_episodes(cfg, n, seed0=seed0)
    jobs = [(s, c, i, out_dir, eps) for i, (s, c) in enumerate(plan)]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    metas = []
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(cfg, ckpt)) as pool:
        for k, m in enumerate(pool.imap_unordered(_job, jobs)):
            if m:
                metas.append(m)
            if (k + 1) % 10 == 0:
                ok = sum(1 for x in metas if x.get("success"))
                print(f"[on-policy] {k + 1}/{len(jobs)} episodes, planner success {ok}/{len(metas)} ({time.time() - t0:.0f}s)",
                      flush=True)
    return metas
