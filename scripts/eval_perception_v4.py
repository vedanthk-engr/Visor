"""Accuracy of the v4 overhead perception (colour pictures only) on rendered validation scenes.

    python scripts/eval_perception_v4.py [--n 12] [--out results/v4/perception_overhead.json]

Scenes 851000 + 1000 c (validation); for every scene: arm parked, 5 random work poses, and for "rim" / "wrong bin" /
"touching" starts the same. A cube counts as detectable when at least half of its silhouette is visible (from MuJoCo's
segmentation picture). Errors are measured in the world frame with the calibrated camera (no base-pose error).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined", "cube_on_rim", "wrong_bin", "cubes_touching"]
_S: dict = {}


def one(job):
    from visor.control.primitives import PARK_Q
    from visor.hw.backend import SimBackend
    from visor.perception.rgb_estimator import RGBEstimator
    from visor.sim.disturb import Disturber
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene, make_reach_check
    if not _S:
        _S["sc"] = Scene()
        _S["seg"] = None
    sc, (cond, seed, nposes) = _S["sc"], job
    rng = np.random.default_rng(seed)
    cfg = sample_scene(seed, cond if cond in CONDS[:6] else "standard", make_reach_check(sc))
    be = SimBackend(sc)
    be.reset_episode(cfg, PARK_Q)
    if cond in CONDS[6:]:
        Disturber(cond, seed).on_reset(sc)
        sc.d.qpos[:6] = PARK_Q
        mujoco.mj_forward(sc.m, sc.d)
    est = RGBEstimator(sc.camera_params(), cfg.base, ik=sc.ik)
    rgb, _ = sc.observe_camera()
    b = est.detect_bins(rgb)
    est.seed_cubes(rgb, None)
    if _S["seg"] is None:
        _S["seg"] = mujoco.Renderer(sc.m, sc.specs["overhead"].h, sc.specs["overhead"].w)
        _S["seg"].enable_segmentation_rendering()
    rows, binerr = [], (1000 * np.linalg.norm(b - sc.bin_xy(), axis=1)).tolist() if b is not None else [np.nan] * 3
    for k in range(nposes + 1):
        q = PARK_Q.copy()
        if k:
            tgt = sc.world_to_base(sc.cube_pos()[rng.integers(3)]) if rng.random() < 0.5 else np.r_[rng.uniform(-0.2, 0.2), -rng.uniform(0.1, 0.22), 0]
            p = np.r_[tgt[:2] + rng.normal(0, 0.02, 2), rng.uniform(0.04, 0.09)]
            q = np.r_[sc.ik.solve_robust(p, rng.uniform(-1.5, 1.5), None)[0], 0.45]
        sc.d.qpos[:6] = q
        sc.d.qvel[:] = 0
        mujoco.mj_forward(sc.m, sc.d)
        rgb, _ = sc.observe_camera()
        g = sc.ik.fk(q[:5])[0]
        t = time.perf_counter()
        o = est.observe(rgb, None, q, 0.45, g)
        ms = 1000 * (time.perf_counter() - t)
        seg = _S["seg"]
        seg.update_scene(sc.d, camera="overhead")
        S = seg.render()[..., 0]
        true = sc.world_to_base(sc.cube_pos())
        for i in range(3):
            full = est._area(np.r_[sc.cube_pos()[i, :2], sc.cube_yaw()[i]], max(0, sc.cube_pos()[i, 2] - .0125))
            e = 1000 * np.linalg.norm(o.cube_pos[i][:2] - true[i][:2])
            dy = (o.cube_yaw[i] - (sc.cube_yaw()[i] - cfg.base[2]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
            rows.append(dict(cond=cond, seed=seed, pose=k, cube=i, frac=float((S == sc.cube_gids[i]).sum() / full), seen=bool(o.cube_visible[i]),
                             err=float(e), z_err=float(1000 * abs(o.cube_pos[i][2] - true[i][2])), yaw=float(np.degrees(abs(dy))), sigma=float(o.extra["sigma_mm"][i]),
                             partial=bool(est.last_partial[i]), in_bin_ok=bool((o.in_bin[i] == sc.in_bin()[i]).all()), rim=bool(est.on_rim[i]), z=float(true[i][2]), ms=ms))
    return rows, binerr, cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--poses", type=int, default=5)
    ap.add_argument("--out", default="results/v4/perception_overhead.json")
    a = ap.parse_args()
    jobs = [(c, 851000 + 1000 * k + 10 * i, a.poses) for k, c in enumerate(CONDS[:6]) for i in range(a.n)]
    jobs += [(c, 965000 + 1000 * k + 10 * i, a.poses) for k, c in enumerate(CONDS[6:]) for i in range(a.n)]
    with Pool(10) as p:
        R = p.map(one, jobs, chunksize=2)
    rows = [x for r in R for x in r[0]]
    out = dict(per_condition={})
    print(f"{'condition':16s} det%   mean  med   p95   max  (mm)  yaw   in-bin ok  bins mm  miss/det")
    for c in CONDS + ["all"]:
        r = [x for x in rows if c in (x["cond"], "all")]
        d = [x for x in r if x["frac"] >= 0.5]
        s = [x for x in d if x["seen"]]
        e = np.array([x["err"] for x in d])
        be = np.array([v for q in R if c in (q[2], "all") for v in q[1]])
        o = dict(n=len(d), detection=len(s) / len(d), mean_mm=float(e.mean()), median_mm=float(np.median(e)), p95_mm=float(np.percentile(e, 95)), max_mm=float(e.max()),
                 yaw_deg=float(np.mean([x["yaw"] for x in s])), in_bin_ok=float(np.mean([x["in_bin_ok"] for x in r])), bin_mean_mm=float(np.nanmean(be)), bins_missed=int(np.isnan(be).sum()),
                 hidden_mean_mm=float(np.mean([x["err"] for x in r if x["frac"] < 0.5] or [0])))
        out["per_condition" if c != "all" else "all"] = {**out["per_condition"], c: o} if c != "all" else o
        print(f"{c:16s} {100*o['detection']:5.1f} {o['mean_mm']:5.2f} {o['median_mm']:5.2f} {o['p95_mm']:5.2f} {o['max_mm']:6.1f}       {o['yaw_deg']:4.1f}   {o['in_bin_ok']:.3f}     {o['bin_mean_mm']:.2f} miss {o['bins_missed']}  hidden {o['hidden_mean_mm']:.1f}")
    out["ms_median"] = float(np.median([x["ms"] for x in rows]))
    print("ms", out["ms_median"])
    bad = sorted([x for x in rows if x["frac"] >= 0.5], key=lambda x: -x["err"])[:12]
    for x in bad:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
