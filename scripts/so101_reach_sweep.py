"""Stage 1: top-down reachability sweep of the active arm (VISOR_ROBOT), in the robot base frame.

For each (r, phi) on a polar grid, checks whether a top-down gripper is IK-feasible at every height the sorting
primitives need (grasp, hover, carry, place) for several cube yaws. Writes results/v3/reach_sweep.json + a plot.

python scripts/so101_reach_sweep.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visor.control.ik import IKSolver
from visor.control.primitives import CARRY_Z, GRASP_Z, HOVER_Z, PLACE_Z
from visor.robot_spec import SPEC


def main() -> None:
    ik = IKSolver()
    rs = np.round(np.arange(0.10, 0.321, 0.01), 3)
    phis = np.arange(-90, 91, 10)
    ok = np.zeros((len(phis), len(rs)), bool)
    for a, ph in enumerate(phis):
        for b, r in enumerate(rs):
            x, y = r * math.sin(math.radians(ph)), -r * math.cos(math.radians(ph))
            good = True
            for z in (GRASP_Z, HOVER_Z, CARRY_Z, PLACE_Z):
                for cyaw in (-0.6, 0.0, 0.6):
                    yaw = ik.best_yaw(np.array([x, y]), cyaw) if z in (GRASP_Z, HOVER_Z) else ik.natural_yaw(np.array([x, y]))
                    ik._cache.clear()
                    ik._recent.clear()
                    _, e, td = ik.solve_robust(np.array([x, y, z]), yaw, None, allow_tilt=False)
                    if not td:
                        good = False
                        break
                if not good:
                    break
            ok[a, b] = good
    ring = {}
    for a, ph in enumerate(phis):
        rr = rs[ok[a]]
        ring[int(ph)] = [float(rr.min()), float(rr.max())] if len(rr) else None
    full = [r for b, r in enumerate(rs) if ok[np.abs(phis) <= 80, b].all()]
    out = dict(robot=SPEC.name, heights=dict(grasp=GRASP_Z, hover=HOVER_Z, carry=CARRY_Z, place=PLACE_Z),
               r_grid=rs.tolist(), phi_grid=phis.tolist(), feasible=ok.tolist(), ring_by_phi=ring,
               r_feasible_for_all_phi_le_80=[float(min(full)), float(max(full))] if full else None)
    Path("results/v3").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/v3/reach_sweep.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.imshow(ok, origin="lower", aspect="auto", extent=[rs[0] - 0.005, rs[-1] + 0.005, phis[0] - 5, phis[-1] + 5],
              cmap="Greens")
    ax.set_xlabel("distance from the shoulder-pan axis r (m)")
    ax.set_ylabel("angle from forward phi (deg)")
    ax.set_title(f"{SPEC.name}: top-down feasible at grasp/hover/carry/place heights (green)")
    fig.tight_layout()
    Path("results/v3/plots").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/v3/plots/reach_sweep.png", dpi=120)
    print(json.dumps({k: v for k, v in out.items() if k in ("robot", "ring_by_phi", "r_feasible_for_all_phi_le_80")}, indent=1))


if __name__ == "__main__":
    main()
