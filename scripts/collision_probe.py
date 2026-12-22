"""Does the collision head see the contacts that happen? Per decision: P(collision) of the chosen action and the
largest over all candidates, against the contact steps the chunk really produced (sim, validation seeds).

    python scripts/collision_probe.py --n 8 --camera-mode overhead_only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "v5" / "perf"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=1050600)
    ap.add_argument("--condition", default="standard")
    ap.add_argument("--camera-mode", default="overhead_only")
    ap.add_argument("--seeds", default="", help="comma list of seed:condition (overrides --n/--base-seed)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.environ.setdefault("VISOR_QUIET", "1")
    from visor.modes import apply_mode, load_mode
    from visor.paths import load_config
    from visor.planning.mpc import VisorAgent
    from visor.seeds import guard_validation
    from visor.sim.randomize import sample_scene
    from visor.sim.scene import Scene
    jobs = [(int(x.split(":")[0]), x.split(":")[1] if ":" in x else a.condition) for x in a.seeds.split(",") if x] or \
        [(a.base_seed + i, a.condition) for i in range(a.n)]
    guard_validation([j[0] for j in jobs])
    base = load_config(ROOT / "config.yaml")
    for kv in a.set:
        k, v = kv.split("=", 1)
        d = base
        for part in k.split(".")[:-1]:
            d = d.setdefault(part, {})
        d[k.split(".")[-1]] = json.loads(v) if v[:1] in "0123456789-[{tf" and v not in ("t", "f") else v
    pack, cfg, wm, _ = load_mode(apply_mode(base, a.camera_mode))
    rows = []
    for seed, cond in jobs:
        sc = Scene()
        ag = VisorAgent(sc, cfg, wm, mode="full", seed=seed)
        last = {}

        def close(now_contacts):
            if last:
                rows.append(dict(last, contacts=now_contacts - last["c0"], seed=seed))
                last.clear()

        def hook(ag_, best, info, obs, g):
            n = len(getattr(sc, "contact_kind", []))
            close(n)
            geo = {}
            if best.cube >= 0 and best.kind in ("reach", "descend", "grasp", "look"):
                walls = obs.extra.get("walls", obs.bin_xy)
                G = ag_.builder.ik.grasp_options(obs.cube_pos[best.cube][:2], obs.cube_yaw[best.cube], walls,
                                                 [obs.cube_pos[j][:2] for j in range(3) if j != best.cube and not obs.held[j]],
                                                 bin_yaw=float(obs.extra.get("bin_yaw", 0.0)), want=ag_.gen.want if hasattr(ag_.gen, "want") else 0.006)
                d = np.abs(np.asarray(walls) - obs.cube_pos[best.cube][:2]).max(axis=1)
                geo = dict(clear_mm=round(1000 * float(G[0, 4]), 1), bin_dist_mm=round(1000 * float(d.min()), 1))
            last.update(c0=n, kind=best.kind, cube=int(best.cube), p_chosen=float(ag_._last_pcoll_chosen), p_max=float(ag_._last_pcoll_max), **geo)

        # the collision head on the last scored set before the decision (CEM refinement included)
        orig = ag._evaluate

        def ev(cs, s_now, obs, prev_best, *k, **kw):
            pred, sc_ = orig(cs, s_now, obs, prev_best, *k, **kw)
            p = np.asarray(pred["events"])[:, 2]
            i = int(np.argmax(sc_["score"]))
            ag._last_pcoll_chosen, ag._last_pcoll_max = float(p[i]), float(p.max())
            return pred, sc_
        ag._evaluate = ev
        ag._last_pcoll_chosen = ag._last_pcoll_max = float("nan")
        ag.on_decision = hook
        r = ag.run_episode(sample_scene(seed, cond), episode_id=0)
        close(len(getattr(sc, "contact_kind", [])))
        for x in rows:
            if x["seed"] == seed and x["contacts"]:
                print("   contact:", {k: x.get(k) for k in ("kind", "cube", "contacts", "clear_mm", "bin_dist_mm", "p_chosen")})
        print(f"seed {seed} {cond}: sorted {r.get('n_sorted', r.get('cubes_correct'))}, contact steps {len(sc.contact_kind)}", flush=True)
    P = np.array([r["p_chosen"] for r in rows]); M = np.array([r["p_max"] for r in rows]); C = np.array([r["contacts"] for r in rows])
    hit = C > 0
    rep = dict(n_decisions=len(rows), decisions_with_contact=int(hit.sum()),
               p_chosen_when_contact=dict(mean=float(np.nanmean(P[hit])) if hit.any() else None, max=float(np.nanmax(P[hit])) if hit.any() else None),
               p_chosen_when_clean=dict(mean=float(np.nanmean(P[~hit])), p95=float(np.nanpercentile(P[~hit], 95))),
               frac_decisions_any_candidate_above={str(t): float(np.mean(M > t)) for t in (0.01, 0.05, 0.1, 0.3, 0.6)},
               contact_by_kind={k: int(sum(r["contacts"] for r in rows if r["kind"] == k)) for k in sorted({r["kind"] for r in rows})},
               recall_at={str(t): float(np.mean(P[hit] > t)) if hit.any() else None for t in (0.01, 0.05, 0.1, 0.3)},
               false_alarm_at={str(t): float(np.mean(P[~hit] > t)) for t in (0.01, 0.05, 0.1, 0.3)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"collision_probe_{a.camera_mode}{a.tag}.json").write_text(json.dumps(dict(report=rep, rows=rows), indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
