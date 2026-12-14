"""Stage 6 evaluation: real-camera perception on sim renders with real-camera degradations.

    python scripts/eval_perception.py [--n 20]

For every condition (standard, layout, lighting, surface = unusual table textures, base_relocation, combined) and
n validation seeds (851000+): scene sampled, ~1/3 of scenes get one cube settled INSIDE its bin and ~1/4 one cube
resting ON a bin rim (sorted-check test). Rendered by the Mock camera with randomized image gaps (noise, blur, colour
gain) and the arm parked; estimators get the true camera (perception isolated from calibration error).
Reports detection rate, xy error, yaw error and sorted-check accuracy for the RGB-only estimator (real camera) and
the depth estimator (sim / depth camera). -> results/v2/perception_eval.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visor.hw.camera import MockCamera  # noqa: E402
from visor.hw.mock_world import Gaps, MockWorld  # noqa: E402
from visor.perception.real_estimator import RealEstimator  # noqa: E402
from visor.perception.state_estimator import StateEstimator  # noqa: E402
from visor.robot_spec import SPEC  # noqa: E402
from visor.sim.randomize import CONDITIONS, sample_scene  # noqa: E402
from visor.sim.scene import Scene, make_reach_check  # noqa: E402


def settle(sc, n=150):
    for _ in range(n):
        mujoco.mj_step(sc.m, sc.d)


def place(sc, i, xy, z, yaw=0.0):
    a = sc.cube_qadr[i]
    sc.d.qpos[a:a + 3] = [xy[0], xy[1], z]
    sc.d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    sc.d.qvel[sc.cube_dadr[i]:sc.cube_dadr[i] + 6] = 0
    mujoco.mj_forward(sc.m, sc.d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    world = MockWorld(Gaps(), Scene(), seed=0)
    sc = world.scene
    chk = make_reach_check(sc)
    rows = []
    rng = np.random.default_rng(0)
    for ci, cond in enumerate(CONDITIONS):
        for k in range(a.n):
            seed = 851000 + 1000 * ci + k
            g = Gaps.random(np.random.default_rng(seed), 1.0)
            g.cam_shift_m, g.cam_rot_deg, g.fovy_scale = [0, 0, 0], [0, 0, 0], 1.0   # perception isolated from calibration
            world.apply_gaps(g)
            scfg = sample_scene(seed, cond, chk)
            world.reset(scfg, SPEC.park_q)
            case = "free"
            r = rng.random()
            j = int(rng.integers(3))
            bxy = sc.bin_xy()[j]
            if r < 0.33:
                place(sc, j, bxy + rng.uniform(-0.012, 0.012, 2), 0.03, rng.uniform(-0.6, 0.6))
                case = "in_bin"
            elif r < 0.58:
                side = rng.integers(4)
                off = np.array([[0.042, 0], [-0.042, 0], [0, 0.042], [0, -0.042]][side]) + rng.uniform(-0.01, 0.01, 2) * [[0, 1], [0, 1], [1, 0], [1, 0]][side]
                place(sc, j, bxy + off, 0.045, rng.uniform(-0.3, 0.3))
                case = "on_rim"
            settle(sc)
            cam_true = sc.camera_params()
            frame = MockCamera(world, with_depth=True).read()
            gt = sc.gt_state()
            true_sorted = sc.sorted_mask()
            for name, est in (("rgb", RealEstimator(cam_true, scfg.base)), ("depth", StateEstimator(cam_true, scfg.base))):
                depth = frame.depth if name == "depth" else None
                ok_bins = est.detect_bins(frame.rgb, depth) is not None
                obs = est.observe(frame.rgb, depth, gt["joints"], SPEC.jaw_open, np.zeros(3))
                for i in range(3):
                    tb = est.world_to_base(gt["cube_pos"][i])
                    e = obs.cube_pos[i] - tb
                    dy = abs(((obs.cube_yaw[i] - (gt["cube_yaw"][i] - scfg.base[2]) + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
                    rows.append(dict(cond=cond, seed=seed, est=name, case=case if i == j else "free", cube=i,
                                     bins_ok=ok_bins, detected=bool(obs.cube_visible[i]),
                                     err_xy_mm=float(1000 * np.hypot(e[0], e[1])), err_z_mm=float(1000 * abs(e[2])),
                                     err_yaw_deg=float(math.degrees(dy)),
                                     sorted_true=bool(true_sorted[i]), sorted_pred=bool(obs.sorted_mask[i])))
        print(f"{cond}: done", flush=True)
    out = {}
    for name in ("rgb", "depth"):
        R = [r for r in rows if r["est"] == name]
        per = {}
        for cond in CONDITIONS + ["ALL"]:
            # acceptance set: cubes on the table or inside a bin; cubes left on / leaning against a rim are reported
            # separately (per_case["on_rim"]) — a tilted cube is not explained by an upright-cube silhouette
            Rc = [r for r in R if (cond == "ALL" or r["cond"] == cond) and r["case"] != "on_rim"]
            det = [r for r in Rc if r["detected"]]
            per[cond] = dict(n=len(Rc), detection_rate=len(det) / max(1, len(Rc)),
                             bins_detected=float(np.mean([r["bins_ok"] for r in Rc])),
                             err_xy_mm_mean=float(np.mean([r["err_xy_mm"] for r in det])) if det else None,
                             err_xy_mm_p95=float(np.percentile([r["err_xy_mm"] for r in det], 95)) if det else None,
                             err_yaw_deg_mean=float(np.mean([r["err_yaw_deg"] for r in det])) if det else None,
                             sorted_check_acc=float(np.mean([r["sorted_true"] == r["sorted_pred"] for r in Rc])))
        cases = {}
        for case in ("free", "in_bin", "on_rim"):
            Rc = [r for r in R if r["case"] == case]
            if Rc:
                cases[case] = dict(n=len(Rc), sorted_true_rate=float(np.mean([r["sorted_true"] for r in Rc])),
                                   sorted_check_acc=float(np.mean([r["sorted_true"] == r["sorted_pred"] for r in Rc])),
                                   err_xy_mm_mean=float(np.mean([r["err_xy_mm"] for r in Rc if r["detected"]] or [np.nan])))
        out[name] = dict(per_condition=per, per_case=cases)
        a_ = per["ALL"]
        print(f"[{name}] detection {a_['detection_rate']:.3f}  xy err mean {a_['err_xy_mm_mean']:.2f} mm "
              f"(p95 {a_['err_xy_mm_p95']:.2f})  yaw {a_['err_yaw_deg_mean']:.1f} deg  sorted-check acc {a_['sorted_check_acc']:.3f}")
        for c, v in cases.items():
            print(f"     {c:7s} n={v['n']:3d} sorted-check acc {v['sorted_check_acc']:.3f}  xy {v['err_xy_mm_mean']:.2f} mm")
    out["n_scenes"] = a.n * len(CONDITIONS)
    out["acceptance_note"] = "detection / error over cubes on the table or inside a bin; on-rim cubes in per_case"
    out["acceptance"] = dict(detection_ge_98=out["rgb"]["per_condition"]["ALL"]["detection_rate"] >= 0.98,
                             err_lt_4mm_all_conditions=all((v["err_xy_mm_mean"] or 99) < 4.0
                                                           for v in out["rgb"]["per_condition"].values()))
    Path("results/v2").mkdir(parents=True, exist_ok=True)
    json.dump(dict(out, rows=rows), open("results/v2/perception_eval.json", "w"), indent=1)
    print("acceptance:", out["acceptance"])


if __name__ == "__main__":
    main()
