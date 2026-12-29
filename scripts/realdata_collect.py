"""Collect labelled practice episodes on the real SO-101 (or Mock): the venue's real dataset (target 60-120 episodes).

    python scripts/realdata_collect.py --camera-mode overhead_wrist --n 60             # real arm (typed MOVE)
    python scripts/realdata_collect.py --backend mock --camera-mode overhead_only --n 30   # rehearsal on Mock

Per episode: a new practice layout (seeds 1300000+, never a test seed), policies alternating between the planner with
exploration and the scripted controller with deliberate failures (offset grasp, early close, drop during carry) that it
then recovers from; automatic outcome labels from perception + touch + wrist (``visor.realdata.labels``); a <= 3 s
operator confirm / correct (``visor.realdata.confirm``); self-reset (the arm un-sorts the cubes) between episodes when
``--self-reset``. Every ``--condition-every`` episodes the operator is asked to change lighting / surface / base.
Writes data/real/<mode>/ (Mock: data/real_mock/<mode>/), dataset.json and docs/DATASET_CARD.md after every episode.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_real import build_backend, confirm, read_unlock  # noqa: E402
from visor.modes import add_mode_arg, apply_mode, load_mode  # noqa: E402
from visor.paths import load_config  # noqa: E402

CONDITIONS = ["standard", "lighting", "surface", "base_relocation", "layout", "combined"]
PROMPTS = dict(standard="standard set-up (default mat, room light, base on its marks)",
               lighting="switch the side lamp on (or dim the room) for the next episodes",
               surface="lay the alternate tabletop mat", base_relocation="move the arm base to the offset marks (2-4 cm)",
               layout="layouts as printed (nothing else changes)", combined="lamp on + alternate mat + base on the offset marks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["real", "mock"], default="real")
    ap.add_argument("--mock_seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1300000, help="practice layout seeds (registry range real_practice)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--explore", type=float, default=0.2)
    ap.add_argument("--failure-rate", dest="failure_rate", type=float, default=0.25)
    ap.add_argument("--self-reset", dest="self_reset", action="store_true")
    ap.add_argument("--condition-every", dest="condition_every", type=int, default=10)
    ap.add_argument("--max-plan-steps", dest="max_plan_steps", type=int, default=90)
    ap.add_argument("--confirm-timeout", dest="confirm_timeout", type=float, default=None, help="auto-accept after S seconds")
    ap.add_argument("--profile", choices=["demo", "medium", "trial"], default="trial")
    ap.add_argument("--config", default="config.yaml")
    add_mode_arg(ap)
    a = ap.parse_args()
    from visor.finale.freeze import assert_can_train
    assert_can_train("collecting training data into the model folder")
    from visor.seeds import guard_validation
    guard_validation(range(a.seed, a.seed + a.n))
    cfg = apply_mode(load_config(a.config), a.camera_mode)
    pack, cfg, wm, fallback = load_mode(cfg)
    cfg["planner"] = dict(cfg["planner"], max_plan_steps=a.max_plan_steps)
    calib_dir = Path(cfg.get("hw", {}).get("calib_dir", "calib")) / ("mock" if a.backend == "mock" else "")
    a.slow = not read_unlock(calib_dir).get("unlocked", False) and a.backend == "real"
    a.wrist_fault = None
    if a.backend == "real":
        confirm("MOVE", f"Autonomous practice: the arm WILL MOVE for {a.n} episodes ({'slow' if a.slow else a.profile} speed, "
                "through the safety layer). Stay out of the taped zone while it runs; stop = Space / pedal / e-stop.")
    from visor.control.self_reset import SelfReset
    from visor.data.real_record import RealStepRecorder
    from visor.planning.mpc import VisorAgent
    from visor.realdata.confirm import ask, mock_operator
    from visor.realdata.dataset import RealDataset
    from visor.realdata.labels import label_episode
    from visor.hw.camera_guard import camera_down, describe, sample_real
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check

    be, calib_dir = build_backend(a, cfg)
    mode = cfg["camera_mode"]
    out = Path(a.out or (ROOT / "data" / ("real_mock" if a.backend == "mock" else "real") / mode))
    ds = RealDataset(out, mode, a.backend)
    guard = None
    if a.backend == "real":
        be.safety.connect()
        from visor.safety.guard import from_config, start_terminal_keys
        guard = from_config(be, cfg, calib_dir, a.profile)
        start_terminal_keys(guard)
    else:
        from visor.safety import profiles
        profiles.apply(be.safety, a.profile)
    timing = []
    try:
        down = camera_down(cfg.get("hw", {}), a.backend == "real")      # camera hangs down: nothing close to the base
        for ep in range(a.n):
            k = ds.next_index()
            seed = a.seed + k
            cond = CONDITIONS[(k // a.condition_every) % len(CONDITIONS)]
            policy = "planner" if ep % 2 else "expert"
            chk = be.world.scene if be.world is not None else None
            scfg = sample_real(seed, cond) if down else sample_scene(seed, cond, make_reach_check(chk) if chk is not None else None)
            if a.backend == "real":
                if k % a.condition_every == 0:
                    print(f"\n*** Operator: {PROMPTS[cond]} ***")
                if not (a.self_reset and ep > 0):
                    input(f"[{ep + 1}/{a.n}] lay out practice sheet {seed} ({cond}):\n{describe(scfg)}\nEnter when the zone is clear...")
            agent = VisorAgent(be, cfg, wm if policy == "planner" else None, mode="full" if policy == "planner" else "scripted", seed=seed)
            if policy == "planner":
                agent.explore_eps, agent.fallback = a.explore, fallback
            else:
                agent.expert.failure_rate = a.failure_rate
            rec = RealStepRecorder()
            agent.recorder = rec
            t0 = time.time()
            s = agent.run_episode(scfg, episode_id=k)
            t_ep = time.time() - t0
            arr = rec.arrays(agent)
            labels = label_episode(arr, s)
            injected = dict(agent.expert.stats.get("injected", {})) if policy == "expert" else {}
            meta = dict(seed=seed, condition=cond, policy=policy, backend=a.backend, camera_mode=s["camera_mode"],
                        scene_config_id=f"{a.backend}_{seed}_{cond}", steps=int(len(arr["target"])),
                        scene_config=dict(scfg.to_dict(), base=list(map(float, agent.est.base)),       # what the rig measured
                                          bin_xy=np.asarray(agent.est.bins_world).round(5).tolist()),
                        sim_time_s=round(float(s["sim_time_s"]), 1), wall_s=round(t_ep, 1), injected=injected,
                        explore_eps=a.explore if policy == "planner" else 0.0, safety=s.get("safety"),
                        checkpoint_id=s.get("checkpoint_id"), base=list(map(float, agent.est.base)))
            e = ds.add(arr, meta, labels)
            t1 = time.time()
            if a.backend == "mock":
                truth = int(be.world.scene.sorted_mask().sum())
                e["labels"]["auto_n_sorted"] = labels["n_sorted"]
                e = mock_operator(ds, k, truth)
                e["truth_n_sorted"] = truth
                ds.save()
            else:
                e = ask(ds, k, a.confirm_timeout)
            t_conf = time.time() - t1
            t_reset = 0.0
            if a.self_reset and ep < a.n - 1:
                t2 = time.time()
                r = SelfReset(agent, seed).run()
                t_reset = time.time() - t2
                print(f"[realdata] self-reset: {r}")
            timing.append(dict(k=k, wall_s=round(t_ep, 1), sim_s=meta["sim_time_s"], confirm_s=round(t_conf, 2), reset_s=round(t_reset, 1)))
            print(f"[realdata] {k:3d} {policy:7s} {cond:15s} auto {labels['n_sorted']}/3 -> confirmed {e['labels']['n_sorted']}/3  "
                  f"grasp fail {labels['counts']['grasp_fail']} recov {labels['counts']['recovery']}  {meta['sim_time_s']} s robot time "
                  f"({t_ep:.1f} s wall)", flush=True)
    finally:
        if be.safety is not None:
            be.safety.stop(True, "realdata_collect exit")
        if guard is not None:
            guard.close()
        ds.index.setdefault("timing", []).extend(timing)
        ds.save()
    s = ds.summarize()
    print(f"[realdata] {s['episodes']} episodes in {out}: train {s['train']} / val {s['val']} / test {s['test']}, "
          f"{s['success']} fully sorted, {s['grasp_fail']} failed grasps, {s['recovery']} recoveries, {s['corrected']} corrected")


if __name__ == "__main__":
    main()
