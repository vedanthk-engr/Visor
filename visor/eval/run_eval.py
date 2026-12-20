"""Evaluation runner: generalization trials and paired ablations on fresh seeds (frozen checkpoint)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

_STATE = {}


def _init_worker(cfg: dict, ckpts: dict, cfgs: dict | None = None):
    """``ckpts``: world models by key. ``cfgs`` (v4): configuration by the same key (camera mode + model set)."""
    import torch

    torch.set_num_threads(1)
    from visor.models.ensemble import WorldModelEnsemble
    from visor.sim.scene import Scene

    _STATE["cfg"], _STATE["cfgs"] = cfg, cfgs or {}
    _STATE["scene"] = Scene()
    _STATE["wms"] = {k: WorldModelEnsemble.load(p) for k, p in ckpts.items()}


def run_job(job: dict) -> dict:
    """job: seed, condition, mode, wm (key), run_id, episode_id, flags; backend sim (default) | mock (gaps_level)."""
    from visor.sim.scene import Scene
    from visor.logging.jsonl_logger import JsonlLogger
    from visor.planning.mpc import VisorAgent
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check

    cfg = _STATE["cfgs"].get(job.get("wm", "default"), _STATE["cfg"])
    wrist = cfg.get("camera_mode", "overhead_only") == "overhead_wrist"
    if job.get("upgrades"):          # per-job upgrade switches (e.g. the "v1 method" baseline: all off)
        cfg = dict(cfg, upgrades=dict(cfg.get("upgrades", {}), **job["upgrades"]))
    sc = _STATE["scene"]
    wm = _STATE["wms"].get(job.get("wm", "default")) if job["mode"] == "full" else None
    logger = JsonlLogger(job["run_id"], root="logs")
    chk_scene = sc
    if job.get("backend", "sim") == "mock":
        # Mock hardware: hidden randomized sim-to-real gaps; the agent sees only robot/camera interfaces
        from visor.hw.factory import make_mock_backend
        from visor.hw.mock_world import Gaps
        from visor.hw.mock_world import MockWorld
        if "mock_world" not in _STATE:      # one world per worker: nominal parameters captured from a pristine model
            _STATE["mock_world"] = MockWorld(Gaps(), Scene(), seed=0)
        world = _STATE["mock_world"]
        gaps = Gaps.random(np.random.default_rng(job["seed"] + 7), level=float(job.get("gaps_level", 1.0)))
        world.apply_gaps(gaps)
        world.rng = np.random.default_rng(job["seed"])
        sc = make_mock_backend(gaps, seed=job["seed"], world=world, with_depth=bool((cfg.get("perception") or {}).get("depth", True)),
                               wrist=wrist)
        chk_scene = world.scene
    agent = VisorAgent(sc, cfg, wm, mode=job["mode"], logger=logger, seed=job["seed"] + 17,
                       use_surprise=job.get("use_surprise", True), use_uncertainty=job.get("use_uncertainty", True),
                       nominal_base=job.get("nominal_base", False))
    if wrist and "fallback" in _STATE["cfgs"]:
        agent.fallback = (_STATE["cfgs"]["fallback"], _STATE["wms"].get("fallback"))
    if job.get("wrist_fault"):                   # v4: the wrist camera fails during the episode
        from visor.hw.camera import StreamFault
        f = StreamFault(*job["wrist_fault"])
        if getattr(agent.sc, "wrist", None) is not None:
            agent.sc.wrist.fault = f
        else:
            agent.sc.wrist_fault = f
    scfg = sample_scene(job["seed"], job["condition"], make_reach_check(chk_scene))
    if job.get("disturb"):
        from visor.sim.disturb import Disturber
        agent.disturber = Disturber(job["disturb"], job["seed"])
    try:
        s = agent.run_episode(scfg, episode_id=job["episode_id"])
    except Exception as e:  # never lose a whole eval to one crash: record it as a failure
        import traceback

        traceback.print_exc()
        s = dict(success=False, cubes_correct=0, error=repr(e), plan_steps=0, sim_time_s=0, retries=0, estops=0,
                 collisions=0, surprises=0, latency_mean_ms=0, latency_p95_ms=0, calib={}, history=[])
    if agent.disturber is not None and getattr(agent.sc, "scene", None) is not None:
        agent.disturber.restore(agent.sc.scene)
    s.update({k: v for k, v in job.items() if k not in ("run_id",)})
    s["log_file"] = f"logs/{job['run_id']}/episode_{job['episode_id']}.jsonl"
    return s


def run_jobs(jobs: list[dict], cfg: dict, ckpts: dict, workers: int | None = None, cfgs: dict | None = None) -> list[dict]:
    from multiprocessing import Pool

    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    out = []
    t0 = time.time()
    with Pool(workers, initializer=_init_worker, initargs=(cfg, ckpts, cfgs)) as pool:
        for k, r in enumerate(pool.imap_unordered(run_job, jobs)):
            out.append(r)
            if not os.environ.get("VISOR_QUIET"):
                print(f"[eval] {k + 1}/{len(jobs)} {r.get('tag', '')} {r['condition']:15s} mode={r['mode']:8s} "
                  f"success={r['success']} cubes={r['cubes_correct']} steps={r['plan_steps']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    out.sort(key=lambda r: (r.get("tag", ""), r["episode_id"]))
    return out
