"""What-If Explorer (v5 Stage 7): at one decision of a scene, what would each alternative action have done?

The scene is re-simulated from its seed up to decision ``step`` (decisions planned from the decision state, as in the
prediction evidence). There the simulator is snapshotted, and the chosen action and the best variant of each other
action are (1) predicted by the world model, exactly as the planner scores them, and (2) executed in physics from the
same snapshot. Side by side: predicted vs real cube positions after 16 steps, events, pictures.

    python scripts/whatif.py --seed 1050500 --condition standard --step 6 [--camera-mode overhead_wrist]
Writes results/v5/whatif/<seed>_<condition>_<step>_<mode>.json (+ one picture per action) and prints its path.
Validation / practice seeds only (never test seeds).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "v5" / "whatif"
CUBE_BGR = [(40, 40, 230), (60, 200, 60), (235, 80, 40)]


class _Stop(Exception):
    pass


def _cubes(S, CUBE_DIM, ROBOT_DIM):
    return np.asarray(S[ROBOT_DIM:ROBOT_DIM + 21]).reshape(3, CUBE_DIM)


def run(seed: int, condition: str, step: int, camera_mode: str = "overhead_wrist", n_alt: int = 6, config: str = "config.yaml") -> dict:
    os.environ.setdefault("VISOR_QUIET", "1")
    from visor.data.dataset import CUBE_DIM, ROBOT_DIM, state_from_obs
    from visor.data.expert import gt_observation
    from visor.modes import apply_mode, load_mode
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene
    guard_validation([seed])
    pack, cfg, wm, _ = load_mode(apply_mode(load_config(ROOT / config), camera_mode))
    cfg = dict(cfg, planner=dict(cfg["planner"], early_look=False), _skip_home=True)
    sc = Scene()
    scfg = sample_scene(seed, condition)
    agent = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
    res: dict = {}
    k = {"n": 0}
    t0 = time.time()

    def hook(ag, best, info, obs, g):
        k["n"] += 1
        if k["n"] < step:
            return
        picks, seen = [best], {(best.kind, best.cube, best.bin)}
        order = np.argsort(-info["scores"]["score"])
        for j in order:                                         # best variant of every other action
            c = info["cands"][j]
            if (c.kind, c.cube, c.bin) not in seen:
                seen.add((c.kind, c.cube, c.bin))
                picks.append(c)
            if len(picks) >= n_alt:
                break
        idx = [int(np.flatnonzero([cc is c for cc in info["cands"]])[0]) for c in picks]
        s_now = state_from_obs(obs, g)
        pred, scores = ag._evaluate(picks, s_now, obs, None)   # the planner's own prediction and score
        snap = sc.snapshot()
        saf = (ag.safety.estop, dict(ag.safety.counts))
        scene = sc
        base = np.asarray(scfg.base, float)
        sp = scene.specs["overhead"]
        now_w = scene.cube_pos().copy()
        now_b = _cubes(state_from_obs(gt_observation(sc), sc.ik.fk(sc.joints()[:5])[0]), CUBE_DIM, ROBOT_DIM)[:, :3]
        rows = []
        for j, c in enumerate(picks):
            sc.restore(snap)
            ag.safety.estop, ag.safety.counts = saf[0], dict(saf[1])
            traj, grip, coll = [], [], 0
            n0 = len(getattr(scene, "contact_kind", []))
            for t in c.chunk[:16]:
                safe, _ = ag.safety.filter(sc.ctrl, t)
                coll += bool(sc.step(safe).get("collision", False))
                traj.append(scene.cube_pos().round(4).tolist())
                grip.append(sc.ik.fk(sc.joints()[:5])[0].round(4).tolist())
            true16_w = scene.cube_pos().copy()
            pc16 = _cubes(pred["state16"][j], CUBE_DIM, ROBOT_DIM)[:, :3]
            pc8 = _cubes(pred["state8"][j], CUBE_DIM, ROBOT_DIM)[:, :3]
            pred16_w = scene.base_to_world(pc16, base)
            err = np.linalg.norm(pred16_w - true16_w, axis=1)
            img = cv2.cvtColor(scene.lens["overhead"](scene.render(sp.mj_name, sp.w, sp.h)), cv2.COLOR_RGB2BGR)
            est = ag.est
            for i in range(3):                                  # predicted +16 (ring) vs real (filled dot)
                (u, v), (u2, v2) = est.project(pred16_w[i:i + 1])[0], est.project(true16_w[i:i + 1])[0]
                cv2.circle(img, (int(u2), int(v2)), 7, CUBE_BGR[i], -1, cv2.LINE_AA)
                cv2.circle(img, (int(u2), int(v2)), 7, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(img, (int(u), int(v)), 13, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.circle(img, (int(u), int(v)), 13, CUBE_BGR[i], 2, cv2.LINE_AA)
            ok, png = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            ev_true = dict(collision_steps=int(coll), contact_steps=len(getattr(scene, "contact_kind", [])) - n0,
                           held=[bool(x) for x in scene.held()], in_bin=scene.in_bin().tolist())
            rows.append(dict(id=int(c.id), chosen=j == 0, kind=c.kind, cube=int(c.cube), bin=int(c.bin), label=c.describe(),
                             score=float(scores["score"][j]), terms={t: float(np.broadcast_to(v, scores["score"].shape)[j]) for t, v in scores["terms"].items()},
                             p_events=dict(zip(["grasp", "place", "collision", "drop"], map(float, pred["events"][j]))),
                             uncertainty=float(pred["uncertainty"][j]),
                             pred8_base=pc8.round(4).tolist(), pred16_base=pc16.round(4).tolist(), pred16_world=pred16_w.round(4).tolist(),
                             true16_world=true16_w.round(4).tolist(), err16_mm=(1000 * err).round(1).tolist(),
                             moved_mm=(1000 * np.linalg.norm(true16_w - now_w, axis=1)).round(1).tolist(),
                             true=ev_true, cube_traj=traj, gripper_traj=grip, picture="data:image/jpeg;base64," + base64.b64encode(png).decode()))
        sc.restore(snap)
        res.update(seed=seed, condition=condition, step=k["n"], camera_mode=camera_mode, checkpoint=getattr(wm, "checkpoint_id", None),
                   n_candidates=len(info["cands"]), chosen_index=idx[0], now_world=now_w.round(4).tolist(), now_base=now_b.round(4).tolist(),
                   observed_base=np.asarray(obs.cube_pos).round(4).tolist(), rows=rows,
                   note="Re-simulated from the scene seed; every action executed from the same simulator snapshot. "
                        "Ring = what the world model predicted after 16 steps, dot = where physics put the cube.")
        raise _Stop

    agent.on_decision = hook
    try:
        agent.run_episode(scfg, episode_id=0)
    except _Stop:
        pass
    if not res:
        raise SystemExit(f"the episode finished after {k['n']} decisions (asked for decision {step})")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--condition", default="standard")
    ap.add_argument("--step", type=int, default=5, help="decision number (1 = first)")
    ap.add_argument("--camera-mode", "--camera_mode", dest="camera_mode", default="overhead_wrist", choices=["overhead_wrist", "overhead_only"])
    ap.add_argument("--n-alt", type=int, default=6)
    ap.add_argument("--json", action="store_true", help="print the result path only")
    a = ap.parse_args()
    r = run(a.seed, a.condition, a.step, a.camera_mode, a.n_alt)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{a.seed}_{a.condition}_{a.step}_{a.camera_mode}.json"
    p.write_text(json.dumps(r))
    if a.json:
        print(json.dumps(dict(path=str(p.relative_to(ROOT)).replace("\\", "/"))))
        return
    print(f"[whatif] seed {a.seed} {a.condition}, decision {r['step']} ({r['n_candidates']} candidates), {r['seconds']} s -> {p}")
    for x in r["rows"]:
        print(f"  {'*' if x['chosen'] else ' '} {x['label']:28s} score {x['score']:7.2f}  P(collision) {x['p_events']['collision']:.2f}  "
              f"error +16 {max(x['err16_mm']):5.1f} mm  real contacts {x['true']['contact_steps']}")


if __name__ == "__main__":
    main()
