"""Dataset generation with the scripted expert.

Per episode (``data/episodes/ep_XXXX.npz``):
  per control step t (T steps, plus the final state at index T):
    time, q (measured joints), target (executed safe joint target), cube_pos (GT, base frame),
    cube_yaw, held, in_bin, collision, grasp_pos (FK, base frame)
  per decision (every ``execute_steps`` steps):
    dec_step, dec_kind, dec_cube, dec_bin, dec_source, perceived cube pos / held / visible
  overhead frames (128x96) every ``frame_every`` steps, scene config, condition, seed, calibration result.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def run_expert_episode(seed: int, condition: str, cfg: dict, save_frames: bool = True) -> dict:
    import mujoco

    from visor.control.primitives import PARK_Q, ChunkBuilder
    from visor.control.safety import SafetyFilter
    from visor.data.expert import ScriptedExpert, gt_observation
    from visor.perception.state_estimator import StateEstimator
    from visor.perception.wiggle_calib import run_wiggle
    from visor.planning.candidates import KINDS, CandidateGenerator
    from visor.sim.randomize import NOMINAL_BASE, sample_scene
    from visor.sim.scene import Scene, make_reach_check

    global _SCENE
    if "_SCENE" not in globals():
        _SCENE = Scene()
    sc = _SCENE
    dcfg = cfg["data"]
    rng = np.random.default_rng(seed + 777)
    scfg = sample_scene(seed, condition, make_reach_check(sc))
    sc.reset(scfg)
    sc.d.qpos[:6] = PARK_Q
    sc.ctrl = PARK_Q.copy()
    sc.d.ctrl[:] = PARK_Q
    mujoco.mj_forward(sc.m, sc.d)
    builder = ChunkBuilder(sc.ik, H=cfg["model"]["horizon"], vmax=cfg["control"].get("chunk_vmax", 1.6))
    gen = CandidateGenerator(builder, n=cfg["planner"]["n_candidates"])
    safety = SafetyFilter(sc.ik, max_joint_speed=cfg["control"]["max_joint_speed"],
                          max_joint_accel=cfg["control"].get("max_joint_accel"))
    est = StateEstimator(sc.camera_params(), NOMINAL_BASE)
    expert = ScriptedExpert(gen, dcfg["failure_rate"], dcfg["explore_rate"], rng)

    rec = {k: [] for k in ["time", "q", "target", "cube_pos", "cube_yaw", "held", "in_bin", "collision", "grasp_pos", "jaw_cmd",
                           "qvel", "act_force", "jaw_contact"]}
    frames = []
    dec = {k: [] for k in ["step", "kind", "cube", "bin", "source", "perc_cube_pos", "perc_held", "perc_visible", "perc_in_bin"]}

    def record_state():
        gt = sc.gt_state()
        rec["time"].append(gt["time"])
        rec["q"].append(gt["joints"])
        rec["cube_pos"].append(sc.world_to_base(gt["cube_pos"]))
        rec["cube_yaw"].append(gt["cube_yaw"] - scfg.base[2])
        rec["held"].append(gt["held"])
        rec["in_bin"].append(gt["in_bin"])
        rec["grasp_pos"].append(sc.world_to_base(gt["grasp_pos"]))
        rec["jaw_cmd"].append(sc.ctrl[5])
        rec["qvel"].append(sc.d.qvel[:6].copy())
        rec["act_force"].append(sc.actuator_force())
        rec["jaw_contact"].append(sc.jaw_contact_type())

    def do_step(target):
        record_state()
        if save_frames and len(rec["time"]) % dcfg["frame_every"] == 1:
            frames.append(sc.render("overhead", *dcfg["frame_size"]))
        info = sc.step(target)
        rec["target"].append(np.asarray(target, float))
        rec["collision"].append(info["collision"])

    # 1) observe from park: bins + cubes
    rgb, depth = sc.observe_camera()
    est.detect_bins(rgb, depth)
    # 2) wiggle self-calibration
    cal = run_wiggle(sc, est, safety, builder, step_cb=do_step)
    if cal["ok"]:
        est.set_base_pose(cal["base"])
    # bins / cube memory need to be re-expressed with the calibrated base (world memory is kept)
    max_steps = dcfg["max_steps"]
    exe = cfg["planner"]["execute_steps"]
    done_at = None
    while len(rec["time"]) < max_steps:
        q = sc.joints()
        rgb, depth = sc.observe_camera()
        perc = est.observe(rgb, depth, q, sc.ctrl[5], sc.ik.fk(q[:5])[0])  # FK is in the base frame
        gobs = gt_observation(sc)
        if gobs.sorted_mask.all():
            if done_at is None:
                done_at = len(rec["time"])
            # retreat to park for one chunk and stop
        cand, src = expert.act(gobs, sc.ctrl.copy(), perc)  # chunks start from the last commanded target
        dec["step"].append(len(rec["time"]))
        dec["kind"].append(KINDS.index(cand.kind))
        dec["cube"].append(cand.cube)
        dec["bin"].append(cand.bin)
        dec["source"].append(src)
        dec["perc_cube_pos"].append(perc.cube_pos)
        dec["perc_held"].append(perc.held)
        dec["perc_visible"].append(perc.cube_visible)
        dec["perc_in_bin"].append(perc.in_bin)
        for t in cand.chunk[:exe]:
            safe, _ = safety.filter(sc.ctrl, t)
            do_step(safe)
        if done_at is not None and len(rec["time"]) >= done_at + 16:
            break
    record_state()  # final state (index T)
    gfinal = gt_observation(sc)
    out = {k: np.array(v) for k, v in rec.items()}
    out.update({f"dec_{k}": np.array(v) for k, v in dec.items()})
    if save_frames and frames:
        out["frames"] = np.array(frames, dtype=np.uint8)
    meta = dict(seed=seed, condition=condition, scene_config=scfg.to_dict(), scene_config_id=scfg.config_id(),
                success=bool(gfinal.sorted_mask.all()), n_sorted=int(gfinal.sorted_mask.sum()),
                steps=len(rec["target"]), calib=cal, expert_stats=expert.stats,
                collisions=int(np.sum(out["collision"])), estops=int(safety.counts["estop"]),
                true_base=scfg.base)
    out["meta"] = np.array(json.dumps(meta))
    return out


def _worker(args):
    seed, condition, cfg, out_dir, idx = args
    path = Path(out_dir) / f"ep_{idx:04d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    t0 = time.time()
    try:
        ep = run_expert_episode(seed, condition, cfg)
    except Exception:
        traceback.print_exc()
        return dict(seed=seed, condition=condition, error=True)
    np.savez_compressed(path, **ep)
    meta = json.loads(str(ep["meta"]))
    meta["wall_s"] = time.time() - t0
    meta["file"] = path.name
    return meta


def plan_episodes(cfg: dict, n: int, seed0: int = 1000) -> list[tuple[int, str]]:
    """Deterministic list of (seed, condition) for data collection (seeds < 100000, never used in eval)."""
    w = cfg["data"]["condition_weights"]
    conds = list(w.keys())
    counts = {c: int(round(n * w[c])) for c in conds}
    diff = n - sum(counts.values())
    counts["standard"] += diff
    out = []
    k = 0
    for c in conds:
        for _ in range(counts[c]):
            out.append((seed0 + k, c))
            k += 1
    return out


def collect(cfg: dict, n: int, out_dir: str = "data/episodes", workers: int | None = None, seed0: int = 1000) -> list[dict]:
    from multiprocessing import Pool

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plan = plan_episodes(cfg, n, seed0=seed0)
    jobs = [(s, c, cfg, out_dir, i) for i, (s, c) in enumerate(plan)]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    metas = []
    with Pool(workers) as pool:
        for k, m in enumerate(pool.imap_unordered(_worker, jobs)):
            metas.append(m)
            if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                ok = sum(1 for x in metas if x.get("success"))
                print(f"[collect] {k + 1}/{len(jobs)} episodes, expert success so far {ok}/{len(metas)}", flush=True)
    return metas
