"""Uncertainty heat-map (v5 Stage 7): where on the table is the world model unsure?

For a scene (sim, validation or practice seed), the planner observes the first decision; then one cube is moved over a
grid of hypothetical positions (everything else unchanged) and, at each, the planner's own reach and descend actions
for that cube are scored by the world-model ensemble. The heat is the ensemble disagreement of the more uncertain of
the two (the same term the planner subtracts as "uncertainty"), drawn over the overhead picture.
Explains the active looks and the caution near bins and table edges.

    python scripts/uncertainty_map.py --seed 1300000 [--cube 0] [--camera-mode overhead_wrist] [--step 0.02]
Writes results/v5/uncertainty/<seed>_<mode>_c<cube>.png (+ .json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "v5" / "uncertainty"


class _Stop(Exception):
    pass


def run(seed: int, cube: int = 0, camera_mode: str = "overhead_wrist", step_m: float = 0.02, condition: str = "standard") -> dict:
    os.environ.setdefault("VISOR_QUIET", "1")
    from visor.data.dataset import state_from_obs
    from visor.modes import apply_mode, load_mode
    from visor.paths import load_config
    from visor.planning.candidates import Candidate
    from visor.planning.mpc import VisorAgent
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene
    guard_validation([seed])
    pack, cfg, wm, _ = load_mode(apply_mode(load_config(ROOT / "config.yaml"), camera_mode))
    cfg = dict(cfg, planner=dict(cfg["planner"], early_look=False), _skip_home=True)
    sc = Scene()
    scfg = sample_scene(seed, condition)
    ag = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
    res: dict = {}
    t0 = time.time()

    def hook(ag_, best, info, obs, g):
        q = np.asarray(ag_.sc.ctrl, float).copy()
        p0 = np.asarray(obs.cube_pos, float).copy()
        base = np.asarray(scfg.base, float)
        xs = np.arange(-0.28, 0.28 + 1e-9, step_m)                      # world frame: the whole table
        ys = np.arange(-0.28, 0.28 + 1e-9, step_m)
        U = np.full((len(ys), len(xs)), np.nan)
        reach = np.zeros_like(U, bool)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                pb = sc.world_to_base(np.array([x, y, 0.0]), base)
                r = float(np.hypot(pb[0], pb[1]))
                if r < 0.08 or r > 0.40:                                  # outside the arm's useful reach
                    continue
                obs.cube_pos[:] = p0
                obs.cube_pos[cube][:2] = pb[:2]
                s_now = state_from_obs(obs, g)
                cs = []
                for kind in ("reach", "descend"):
                    try:
                        cs.append(ag_.gen.build(Candidate(kind, cube=cube, params={}), q, obs))
                    except Exception:
                        pass
                if not cs:
                    continue
                for k, c in enumerate(cs):
                    c.id = k
                pred, _ = ag_._evaluate(cs, s_now, obs, None)
                U[iy, ix] = float(np.max(pred["uncertainty"]))
                reach[iy, ix] = True
        obs.cube_pos[:] = p0
        # picture: the overhead camera of the scene, heat drawn per grid cell (projected corners)
        sp = sc.specs["overhead"]
        img = cv2.cvtColor(sc.lens["overhead"](sc.render(sp.mj_name, sp.w, sp.h)), cv2.COLOR_RGB2BGR)
        lo, hi = np.nanpercentile(U, 5), np.nanpercentile(U, 95)
        heat = np.zeros_like(img)
        mask = np.zeros(img.shape[:2], np.uint8)
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                if not reach[iy, ix]:
                    continue
                h = step_m / 2
                corners_w = np.array([[x - h, y - h, 0.0], [x + h, y - h, 0.0], [x + h, y + h, 0.0], [x - h, y + h, 0.0]])
                uv = ag_.est.project(corners_w).astype(np.int32)
                v = float(np.clip((U[iy, ix] - lo) / max(hi - lo, 1e-9), 0, 1))
                col = cv2.applyColorMap(np.uint8([[int(255 * v)]]), cv2.COLORMAP_INFERNO)[0, 0].tolist()
                cv2.fillConvexPoly(heat, uv, col)
                cv2.fillConvexPoly(mask, uv, 255)
        a = (mask > 0)[..., None]
        out = np.where(a, (0.45 * img + 0.55 * heat).astype(np.uint8), img)
        for i in range(3):                                                # the real cubes, for reference
            uv = ag_.est.project(sc.base_to_world(p0[i:i + 1], base))[0]
            cv2.circle(out, (int(uv[0]), int(uv[1])), 9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (20, 20, 24), -1)
        cv2.putText(out, f"World-model ensemble disagreement if cube {cube} were here (dark = sure, bright = unsure)", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        res.update(seed=seed, condition=condition, camera_mode=camera_mode, cube=cube, step_m=step_m, checkpoint=getattr(wm, "checkpoint_id", None),
                   frame="world", xs=xs.round(3).tolist(), ys=ys.round(3).tolist(), uncertainty=np.where(np.isnan(U), None, U.round(6)).tolist(),
                   p5=float(lo), p95=float(hi), cells=int(reach.sum()), image=out)
        raise _Stop

    ag.on_decision = hook
    try:
        ag.run_episode(scfg, episode_id=0)
    except _Stop:
        pass
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1300000)
    ap.add_argument("--cube", type=int, default=0)
    ap.add_argument("--camera-mode", "--camera_mode", dest="camera_mode", default="overhead_wrist", choices=["overhead_wrist", "overhead_only"])
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--condition", default="standard")
    a = ap.parse_args()
    r = run(a.seed, a.cube, a.camera_mode, a.step, a.condition)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{a.seed}_{a.camera_mode}_c{a.cube}"
    cv2.imwrite(str(stem.with_suffix(".png")), r.pop("image"))
    stem.with_suffix(".json").write_text(json.dumps(r))
    print(f"[uncertainty] {r['cells']} cells in {r['seconds']} s -> {stem.with_suffix('.png')}  (p5 {r['p5']:.4g}, p95 {r['p95']:.4g})")


if __name__ == "__main__":
    main()
