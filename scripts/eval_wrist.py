"""Accuracy of the wrist camera branch on randomised pictures (validation seeds 965500+; no test seeds).

    python scripts/eval_wrist.py [--n 40] [--out results/v4/wrist_geometry.json]

The gripper is put above cubes and bins the way a pick does, with hidden encoder zero errors (forward kinematics is then
wrong, like on the real arm) and a hidden mount error. Compared with the truth in the gripper frame.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"]


def views(sc, seed: int, cond: str, rng, enc_deg: float = 1.0, n: int = 12):
    """Yields (kind, encoder joints, target cube, rgb, truth) for one scene."""
    from visor.perception.wrist_estimator import SITE_TO_JAW
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import make_reach_check, yaw_quat
    scfg = sample_scene(seed, cond, make_reach_check(sc))
    sc.reset(scfg)
    d, m = sc.d, sc.m
    home = d.qpos.copy()
    off = np.r_[np.radians(rng.uniform(-enc_deg, enc_deg, 5)), 0.0]
    for k in range(n):
        d.qpos[:] = home
        d.qvel[:] = 0
        i = int(rng.integers(3))
        kind = ["hover", "low", "held", "held_rim", "far"][k % 5]
        cb = sc.world_to_base(sc.cube_pos())[i]
        bb = sc.world_to_base(np.c_[sc.bin_xy(), np.zeros(3)])
        yaw = rng.uniform(-0.8, 0.8)
        if kind in ("hover", "low", "far"):
            r = dict(hover=0.02, low=0.012, far=0.07)[kind]
            p = np.r_[cb[:2] + rng.uniform(-r, r, 2), dict(hover=rng.uniform(0.05, 0.08), low=rng.uniform(0.022, 0.045), far=rng.uniform(0.06, 0.09))[kind]]
            jaw = rng.uniform(0.26, 0.45)
        else:
            j = i if rng.random() < 0.7 else int(rng.integers(3))
            r = 0.012 if kind == "held" else 0.055
            p = np.r_[bb[j][:2] + rng.uniform(-r, r, 2), rng.uniform(0.06, 0.08)]
            jaw = 0.12
        q5, err, ok = sc.ik.solve_robust(p, yaw, None, allow_tilt=True)
        d.qpos[:6] = np.r_[q5, jaw]
        mujoco.mj_kinematics(m, d)
        gw, gR = d.site_xpos[sc.site_grasp].copy(), d.site_xmat[sc.site_grasp].reshape(3, 3) @ SITE_TO_JAW
        if kind.startswith("held"):
            a = sc.cube_qadr[i]
            loc = np.array([rng.uniform(-0.001, 0.001), rng.uniform(-0.005, 0.005), -0.0075 + rng.uniform(-0.002, 0.002)])
            d.qpos[a:a + 3] = gw + gR @ loc
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, gR.ravel())
            d.qpos[a + 3:a + 7] = qq
        mujoco.mj_forward(m, d)
        if kind in ("low", "hover") and (sc.arm_collision() and kind == "hover"):
            continue
        cw = sc.cube_pos()
        truth = dict(offset=((cw - gw) @ gR), held=i if kind.startswith("held") else -1, gw=gw, gR=gR, cubes=cw, bins=sc.bin_xy(), bin_off=(np.c_[sc.bin_xy(), np.zeros(3)] - gw) @ gR, cube_yaw=sc.cube_yaw())
        yield kind, d.qpos[:6] + off, i, sc.observe_wrist(), truth


def true_landing(tr, i) -> int:
    """Where the held cube would come to rest, from the truth."""
    from visor.perception.wrist_estimator import landing
    return landing(tr["cubes"][i][:2], float(tr["cube_yaw"][i]), tr["bins"])[:2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--enc", type=float, default=1.0)
    ap.add_argument("--out", default="results/v4/wrist_geometry.json")
    a = ap.parse_args()
    from visor.perception.wrist_estimator import WristEstimator
    from visor.sim.scene import Scene
    sc = Scene()
    rows, t_ms = [], []
    for ci, c in enumerate(CONDS):
        for s in range(a.n):
            seed = 965500 + 100 * ci + s
            rng = np.random.default_rng(seed)
            est = None
            for kind, q, i, rgb, tr in views(sc, seed, c, rng, a.enc):
                est = est or WristEstimator(sc.wrist_mount(), sc.ik)
                # what the overhead camera would know: the true scene seen through a slightly wrong base and arm
                base = sc.cfg.base
                cubes = sc.world_to_base(tr["cubes"]) + rng.normal(0, 0.002, (3, 3)) * [1, 1, 0]
                bins = sc.world_to_base(np.c_[tr["bins"], np.zeros(3)])[:, :2] + rng.normal(0, 0.002, 2)
                h = tr["held"]
                t0 = time.perf_counter()
                W = est.look(rgb, q, bins, cubes, sc.cube_yaw() - base[2], bin_yaw=-base[2], jaw_cmd=-0.15 if h >= 0 else 0.45, held=h)
                t_ms.append((time.perf_counter() - t0) * 1000)
                for k in range(3):
                    e = 1000 * np.linalg.norm(W.offset[k] - tr["offset"][k][:2]) if W.visible[k] else None
                    rows.append(dict(cond=c, seed=seed, kind=kind, target=k == i, cube=k, held=k == h, seen=bool(W.visible[k]), err=e,
                                     sigma=1000 * float(W.sigma[k]) if W.visible[k] else None, d=1000 * float(np.linalg.norm(tr["offset"][k])),
                                     held_p=float(W.held[k])))
                    if np.isfinite(W.bin_xy[k]).all():
                        bo = ((np.r_[W.bin_xy[k], 0] - est.g) @ est.Rg)[:2]
                        rows.append(dict(cond=c, kind="bin", err=1000 * float(np.linalg.norm(bo - tr["bin_off"][k][:2])), sigma=1000 * float(W.bin_sigma[k])))
                if h < 0:                                    # hidden from above: last overhead position 1.5-3 cm wrong
                    a_, r_ = rng.uniform(0, 2 * np.pi), rng.uniform(0.015, 0.03)
                    old = cubes.copy()
                    old[i, :2] += r_ * np.array([np.cos(a_), np.sin(a_)])
                    F = est.look(rgb, q, bins, old, sc.cube_yaw() - base[2], bin_yaw=-base[2], jaw_cmd=0.45, held=-1)
                    g_t = sc.world_to_base(tr["gw"])
                    want = sc.world_to_base(tr["cubes"])[i][:2]
                    d_ = 1000 * float(np.linalg.norm(want - g_t[:2]))
                    rows.append(dict(cond=c, kind="fill", seed=seed, seen=bool(F.visible[i]), before=1000 * r_, d=d_,
                                     err=1000 * float(np.linalg.norm(F.pos[i][:2] - want)) if F.visible[i] else None,
                                     err_gripper=1000 * float(np.linalg.norm(F.offset[i] - tr["offset"][i][:2])) if F.visible[i] else None))
                if h >= 0:
                    v, cl = true_landing(tr, h)
                    rows.append(dict(cond=c, kind="landing", seed=seed, true=v, pred=W.rim, clear_true=1000 * cl, clear=W.clear_mm, seen=W.extra["held_seen"]))
    f = lambda rs: np.array([r["err"] for r in rs if r["err"] is not None])
    q = lambda e: f"n {len(e):4d} mean {e.mean():5.2f} median {np.median(e):5.2f} p95 {np.percentile(e, 95):5.2f} max {e.max():5.1f}" if len(e) else "none"
    cub = [r for r in rows if r["kind"] not in ("bin", "landing", "fill")]
    near = [r for r in cub if r["target"] and not r["held"] and r["d"] < 100]
    print("target cube within 10 cm:", q(f(near)), f"seen {np.mean([r['seen'] for r in near]):.3f}")
    for k in ("hover", "low", "far"):
        s = [r for r in cub if r["kind"] == k and r["target"]]
        print(f"   {k:6s}", q(f(s)), f"seen {np.mean([r['seen'] for r in s]):.3f}")
    print("held cube:", q(f([r for r in cub if r["held"]])), f"seen {np.mean([r['seen'] for r in cub if r['held']]):.3f}")
    print("other cubes:", q(f([r for r in cub if not r["target"] and not r["held"]])))
    print("bins:", q(f([r for r in rows if r["kind"] == "bin"])))
    fl = [r for r in rows if r["kind"] == "fill"]
    fill = dict(n=len(fl), found=float(np.mean([r["seen"] for r in fl])), before_mm=float(np.mean([r["before"] for r in fl])), after_mm=float(f(fl).mean()), after_p95_mm=float(np.percentile(f(fl), 95)),
                relative_to_gripper_mm=float(np.mean([r["err_gripper"] for r in fl if r["seen"]])),
                per_condition={c: dict(found=float(np.mean([r["seen"] for r in fl if r["cond"] == c])), after_mm=float(f([r for r in fl if r["cond"] == c]).mean())) for c in CONDS})
    print("hidden from above:", {k: v if isinstance(v, dict) else round(v, 3) for k, v in fill.items()})
    L = [r for r in rows if r["kind"] == "landing"]
    clear = [r for r in L if abs(r["clear_true"]) > 2]
    print(f"landing: {np.mean([r['true'] == r['pred'] for r in L]):.3f} of {len(L)}; more than 2 mm from the limit: {np.mean([r['true'] == r['pred'] for r in clear]):.3f} of {len(clear)}")
    hp = np.array([[r["held_p"], r["held"], r["kind"] == "low" and r["target"]] for r in cub])
    print("held share: held min/5%", np.percentile(hp[hp[:, 1] > 0, 0], [0, 5]).round(2), " not held, hover/far 95%/max", np.percentile(hp[(hp[:, 1] == 0) & (hp[:, 2] == 0), 0], [95, 100]).round(2))
    print("ms", np.median(t_ms).round(2), np.percentile(t_ms, 95).round(2))
    worst = sorted([r for r in near if r["err"]], key=lambda r: -r["err"])[:5]
    print(*worst, sep="\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(occlusion_fill=fill, rows=rows, ms_median=float(np.median(t_ms)), enc_deg=a.enc), open(a.out, "w"), default=float)


if __name__ == "__main__":
    main()
